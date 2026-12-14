"""A streaming classifier at 10 ms, and what look-ahead buys.

Follows the benchmark's rules: a decision every 10 ms, features that use audio only up to the end of
frame t (plus an explicit look-ahead L), boundary metrics at a 5% false-alarm rate. Features are
MFCCs + log energy, 20 ms deltas, past-300 ms mean and std, and causal constellation counts.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.ndimage import maximum_filter, maximum_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .. import paths
from ..data import CONDITIONS, N_FRAMES, Dataset
from ..features import MEL_FB
from .common import COLORS, SHORT, SYSTEM_FMT, Report, add_bench_vads, score_systems
from .constellation import BAND, FREQS, HOP_S, N_FFT

ALIGN = 3       # STFT frame k's 32 ms window ends inside 10 ms frame k+3 → shift so features never see the future
CTX_N = 30      # 300 ms of past context
PEAK_PAST = 14  # causal peak neighbourhood: current + 14 previous frames (140 ms)
LOOKAHEADS_MS = [0, 50, 200]


def _roll(x, n, fn):
    return getattr(pd.DataFrame(x).rolling(n, min_periods=1), fn)().values


def frame_features(a: np.ndarray) -> np.ndarray:
    """(N_FRAMES, 58) causal features; row t uses audio up to the end of 10 ms frame t."""
    n = (len(a) - N_FFT) // HOP_S
    idx = np.arange(N_FFT)[None, :] + HOP_S * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(a[idx] * np.hanning(N_FFT), axis=1)) ** 2
    base = np.column_stack([dct(np.log(P @ MEL_FB.T + 1e-10), type=2, axis=1, norm="ortho")[:, :13],
                            np.log(P.sum(1) + 1e-10)])
    delta = base - np.vstack([np.repeat(base[:1], 2, 0), base[:-2]])
    mean, std = _roll(base, CTX_N, "mean"), np.nan_to_num(_roll(base, CTX_N, "std"))

    # Causal constellation: max over ±10 bins and the past 140 ms; threshold = loudest bin in the past 1 s − 30 dB.
    S = 10 * np.log10(P.T + 1e-10); S[~BAND] = -200
    local = maximum_filter1d(maximum_filter(S, size=(21, 1), mode="constant", cval=-200),
                             size=PEAK_PAST + 1, axis=1, origin=PEAK_PAST // 2, mode="constant", cval=-200)
    running_max = pd.Series(S.max(0)).rolling(100, min_periods=1).max().values
    pk = (S == local) & (S > running_max[None, :] - 30)
    cnt = pk.sum(0).astype(float)
    hz_sum = (pk * FREQS[:, None]).sum(0)
    c300, h300 = _roll(cnt, CTX_N, "sum")[:, 0], _roll(hz_sum, CTX_N, "sum")[:, 0]
    peak_feats = np.column_stack([c300, np.where(c300 > 0, h300 / np.maximum(c300, 1), 0)])

    X = np.hstack([base, delta, mean, std, peak_feats]).astype(np.float32)
    X = np.vstack([np.repeat(X[:1], ALIGN, 0), X])[:N_FRAMES]
    if len(X) < N_FRAMES:
        X = np.vstack([X, np.repeat(X[-1:], N_FRAMES - len(X), 0)])
    return X


def with_lookahead(X: np.ndarray, rows: np.ndarray, L: int) -> np.ndarray:
    """Features at t, plus (if L > 0) the same features at t + L frames."""
    if L == 0:
        return X[rows]
    return np.hstack([X[rows], X[np.minimum(rows + L, len(X) - 1)]])


def cross_validate(clips, XF, TF) -> dict:
    """Held-out P(speech) per movie for each look-ahead, 5 folds grouped by movie."""
    vids = np.array(clips)
    probs = {L: {} for L in LOOKAHEADS_MS}
    for tr_idx, te_idx in GroupKFold(n_splits=5).split(vids, groups=vids):
        for L_ms in LOOKAHEADS_MS:
            L = L_ms // 10
            Xs, ys = [], []
            for v in vids[tr_idx]:
                rows = np.flatnonzero(TF[v] >= 0)[::4]          # every 4th labelled frame
                Xs.append(with_lookahead(XF[v], rows, L)); ys.append(TF[v][rows])
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)
            clf.fit(np.vstack(Xs), np.concatenate(ys))
            for v in vids[te_idx]:
                probs[L_ms][v] = clf.predict_proba(with_lookahead(XF[v], np.arange(N_FRAMES), L))[:, 1].astype(np.float32)
    return probs


def plot_tradeoff(r: Report, cmp: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    gbr = cmp.loc[[f"frame GB, lookahead {L} ms" for L in LOOKAHEADS_MS]]
    for ax, col, lab in [(axes[0], "ROC-AUC", "ROC-AUC (10 ms frames)"),
                         (axes[1], "first 200 ms clipped", "first 200 ms of speech missed")]:
        ax.plot(gbr["latency ms"], gbr[col], color="#2a78d6", lw=2, marker="o", ms=8, label="frame classifier (GB)")
        for x, yv, L in zip(gbr["latency ms"], gbr[col], LOOKAHEADS_MS):
            ax.annotate(f"L={L} ms", (x, yv), textcoords="offset points", xytext=(6, 6), fontsize=8, color="#52514e")
        for name in cmp.index:
            if "benchmark VAD" in name:
                row = cmp.loc[name]
                ax.scatter(row["latency ms"], row[col], color="#a3a29d", s=60, zorder=3)
                ax.annotate(name.split(" ")[0], (row["latency ms"], row[col]), textcoords="offset points",
                            xytext=(6, -12), fontsize=8, color="#52514e")
        ax.set_xlabel("algorithmic latency (ms)"); ax.set_title(lab)
    axes[1].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    r.fig(fig, "tradeoff", "Accuracy and clipped onsets vs latency")


def plot_example(r: Report, v, CF, probs, silero):
    t0, t1 = 120, 132
    sl = slice(t0 * 100, t1 * 100); tt = np.arange(sl.start, sl.stop) / 100
    fig, axes = plt.subplots(2, 1, figsize=(13, 3.6), sharex=True, gridspec_kw={"height_ratios": [0.35, 1]})
    cw = CF[v][sl]
    for i, lab in enumerate(CONDITIONS):
        axes[0].fill_between(tt, 0, 1, where=cw == i, color=COLORS[lab], step="post", linewidth=0, label=SHORT[lab])
    axes[0].set_yticks([]); axes[0].grid(False)
    axes[0].legend(ncol=4, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.9))
    axes[0].set_title(f"{v} · {t0}–{t1}s · reference labels (top) and P(speech) (bottom)", pad=20)
    axes[1].plot(tt, probs[v][sl], color="#2a78d6", lw=1.5, label="frame GB, causal (L=0)")
    if silero is not None:
        axes[1].plot(tt, silero[v][sl], color="#52514e", lw=1.2, label="silero")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("P(speech)"); axes[1].set_xlabel("seconds")
    axes[1].legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    r.fig(fig, "example", "Reference labels and P(speech) on a held-out movie")


def main():
    r = Report("lookahead", "A streaming classifier at 10 ms, and what look-ahead buys")
    ds = Dataset(paths.DATA)
    clips = ds.sample()
    XF, TF, CF = {}, {}, {}
    for v in clips:
        XF[v] = frame_features(ds.read(v))
        CF[v], TF[v] = ds.labels(v)
    r.p(f"{len(clips)} movies × {N_FRAMES:,} frames × {XF[clips[0]].shape[1]} features.")
    probs = cross_validate(clips, XF, TF)

    systems = {f"frame GB, lookahead {L} ms": (probs[L], 10 + L) for L in LOOKAHEADS_MS}
    add_bench_vads(systems, clips)
    T, C = np.concatenate([TF[v] for v in clips]), np.concatenate([CF[v] for v in clips])
    cmp = score_systems(systems, clips, T, C)
    r.h("Results (same movies, 10 ms frames, benchmark metrics)")
    r.table(cmp, fmt=SYSTEM_FMT)
    plot_tradeoff(r, cmp)
    silero = systems.get("silero (benchmark VAD)", (None,))[0]
    plot_example(r, clips[0], CF, probs[0], silero)
    r.write()
