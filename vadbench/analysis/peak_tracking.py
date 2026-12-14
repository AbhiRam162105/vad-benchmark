"""Peak-frequency tracking as a VAD feature: the strongest spectral peak estimated every 1 ms,
and how it moves over the last 30 ms. How precise can it be, what do trajectories look like, and
does it help a 10 ms classifier on its own or on top of MFCCs?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.patches import Patch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .. import paths
from ..data import CLIP_START, CONDITIONS, N_FRAMES, SR, Dataset
from ..features import MFCC_COLS, TRACK_COLS, TRACK_N, mfcc_features, track_features, track_peaks
from .common import COLORS, SHORT, SYSTEM_FMT, Report, add_bench_vads, score_systems
from .dataset import load_label_table


def precision(r: Report):
    r.h("1. How precise can the peak frequency be?")
    rng = np.random.default_rng(0)
    f0 = 440.1234567891
    t = np.arange(SR * 2) / SR
    rows = []
    for snr in [60, 40, 20, 10, 0]:
        x = np.sin(2 * np.pi * f0 * t) + rng.normal(0, np.sqrt(0.5 / 10 ** (snr / 10)), len(t))
        hz, _ = track_peaks(x.astype(np.float32))
        err = hz - f0
        rows.append({"SNR dB": snr, "mean estimate Hz": f"{hz.mean():.10f}", "bias Hz": err.mean(),
                     "spread (std) Hz": err.std(), "mean |error| Hz": np.abs(err).mean()})
    r.p(f"A {f0} Hz tone, 2 s, Hann window, parabolic interpolation on log magnitude.")
    r.table(pd.DataFrame(rows).set_index("SNR dB"), default="{:.4f}")


def trajectories(r: Report, ds: Dataset, labels, clips):
    r.h("2. What the 1 ms trajectories look like")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
    for ax, lab in zip(axes, CONDITIONS):
        row = labels[(labels.label == lab) & labels.video.isin(clips)].sort_values("dur").iloc[-1]
        s = row.start - CLIP_START + 0.5
        a, _ = sf.read(ds.audio[row.video], dtype="float32", start=int(s * SR), frames=int(3.1 * SR))
        hz, _ = track_peaks(a)
        ax.scatter(np.arange(len(hz)) / 1000, hz, s=1.5, color=COLORS[lab], linewidths=0)
        ax.set_title(SHORT[lab]); ax.set_xlabel("s"); ax.set_xlim(0, 3); ax.set_ylim(0, 4000)
    axes[0].set_ylabel("strongest peak (Hz)")
    fig.tight_layout()
    r.fig(fig, "trajectories", "Strongest peak every 1 ms, 3 s of each label")


def feature_view(r: Report, XT_all, T, C):
    r.h("3. Features")
    rng = np.random.default_rng(0)
    show = ["pk_slope_hz_per_ms", "pk_jitter_hz", "pk_jumps", "pk_range_hz"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    for ax, col in zip(axes, show):
        vals = XT_all[:, TRACK_COLS.index(col)]
        lo, hi = np.percentile(vals[T >= 0], [1, 99])
        bins = np.linspace(lo, hi, 50) if col != "pk_jumps" else np.arange(-0.5, TRACK_N, 1)
        for ci, lab in enumerate(CONDITIONS):
            sel = np.flatnonzero(C == ci)
            sel = rng.choice(sel, min(len(sel), 200_000), replace=False)
            ax.hist(vals[sel], bins=bins, density=True, histtype="step", lw=2, color=COLORS[lab], label=SHORT[lab])
        ax.set_title(col); ax.set_yticks([])
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    r.fig(fig, "features", "Trajectory features by label")

    keep = T >= 0
    single = {}
    for j, col in enumerate(TRACK_COLS[:8]):
        auc = roc_auc_score(T[keep], XT_all[keep, j])
        single[col] = {"ROC-AUC": max(auc, 1 - auc), "higher means": "speech" if auc >= .5 else "non-speech"}
    r.p("Single-feature frame-level AUC (speech vs non-speech), sign-flipped so it is ≥ 0.5:")
    r.table(pd.DataFrame(single).T.sort_values("ROC-AUC", ascending=False))


def fit(X, y):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0).fit(X, y)


def classifiers(r: Report, clips, XT, XM, TF, T, C):
    r.h("4. Classifiers at 10 ms")
    featsets = {
        "peak tracking only": lambda v: XT[v],
        "MFCC only": lambda v: XM[v],
        "MFCC + peak tracking": lambda v: np.hstack([XM[v], XT[v]]),
    }
    vids = np.array(clips)
    probs = {k: {} for k in featsets}
    for tr_i, te_i in GroupKFold(n_splits=5).split(vids, groups=vids):
        for name, get in featsets.items():
            X = np.vstack([get(v)[np.flatnonzero(TF[v] >= 0)[::4]] for v in vids[tr_i]])
            y = np.concatenate([TF[v][np.flatnonzero(TF[v] >= 0)[::4]] for v in vids[tr_i]])
            clf = fit(X, y)
            for v in vids[te_i]:
                probs[name][v] = clf.predict_proba(get(v))[:, 1].astype(np.float32)

    systems = add_bench_vads({f"GB: {k}": (p, 10) for k, p in probs.items()}, clips)
    res = score_systems(systems, clips, T, C).sort_values("ROC-AUC", ascending=False)
    r.table(res, fmt=SYSTEM_FMT)

    order = res["ROC-AUC"].sort_values()
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 0.8))
    col = ["#a3a29d" if "benchmark" in n else ("#eb6834" if "peak" in n else "#2a78d6") for n in order.index]
    ax.barh(range(len(order)), order.values, color=col, height=0.6)
    for i, v in enumerate(order.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(order)), order.index); ax.set_xlim(0.5, 1); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color="#eb6834", label="uses peak tracking"), Patch(color="#2a78d6", label="MFCC only"),
                       Patch(color="#a3a29d", label="benchmark VAD")], frameon=False, loc="lower right")
    ax.set_xlabel("ROC-AUC, 10 ms frames, held-out movies"); ax.set_title("Does peak tracking help a 10 ms VAD?")
    r.fig(fig, "classifiers", "Peak tracking vs MFCC classifiers")

    # In the combined model, how much does each family carry? Shuffle a family on one held-out fold.
    tr_i, te_i = next(GroupKFold(n_splits=5).split(vids, groups=vids))
    both = lambda v: np.hstack([XM[v], XT[v]])
    clf = fit(np.vstack([both(v)[np.flatnonzero(TF[v] >= 0)[::4]] for v in vids[tr_i]]),
              np.concatenate([TF[v][np.flatnonzero(TF[v] >= 0)[::4]] for v in vids[tr_i]]))
    Xte = np.vstack([both(v)[TF[v] >= 0] for v in vids[te_i]])
    yte = np.concatenate([TF[v][TF[v] >= 0] for v in vids[te_i]])
    base = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    nM = len(MFCC_COLS)
    rng = np.random.default_rng(0)
    drop = {}
    for name, sl in {"MFCC": slice(0, nM), "peak tracking": slice(nM, nM + len(TRACK_COLS))}.items():
        Xs = Xte.copy(); Xs[:, sl] = Xs[rng.permutation(len(Xs)), sl]
        drop[name] = base - roc_auc_score(yte, clf.predict_proba(Xs)[:, 1])
    r.p(f"Combined model, held-out fold AUC {base:.3f}. AUC lost when a whole family is shuffled:")
    r.table(pd.Series(drop).to_frame("AUC lost"))


def main():
    r = Report("peak_tracking", "Peak-frequency tracking as a VAD feature")
    ds = Dataset(paths.DATA)
    labels = load_label_table(paths.DATA / "labels.csv")
    clips = ds.sample()
    precision(r)
    trajectories(r, ds, labels, clips)
    XT, XM, TF, CF = {}, {}, {}, {}
    for v in clips:
        a = ds.read(v)
        XT[v], XM[v] = track_features(a, N_FRAMES), mfcc_features(a, N_FRAMES)
        CF[v], TF[v] = ds.labels(v)
    T, C = np.concatenate([TF[v] for v in clips]), np.concatenate([CF[v] for v in clips])
    r.p(f"{len(T):,} frames from {len(clips)} movies.")
    feature_view(r, np.concatenate([XT[v] for v in clips]), T, C)
    classifiers(r, clips, XT, XM, TF, T, C)
    r.write()
