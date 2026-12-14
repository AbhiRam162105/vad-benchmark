"""Spectral-peak constellations (the idea behind audio fingerprinting) as speech cues.

Maps, peak density and placement, pair geometry, single-feature AUCs, and a per-second probe that
combines them, with and without MFCCs. The probe decides once per second and uses the next second as
context, so it can't run live; `lookahead.py` rebuilds it under real VAD rules.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.fft import dct
from scipy.ndimage import maximum_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import paths
from ..data import CLIP_START, CONDITIONS, HOP, N_FRAMES, SR, Dataset
from ..features import MEL_FB
from .acoustics import frame_spectra
from .common import BENCH_VADS, COLORS, SHORT, Report, cached_probs, flipped_auc
from .dataset import load_label_table

N_FFT, HOP_S = 512, 160
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
NEIGH = (21, 15)          # (freq bins, frames)
TOP_PCT = 95              # keep peaks in the loudest 5% of in-band bins
BAND = (FREQS >= 80) & (FREQS <= 7600)
FANOUT, MAX_DT, MAX_DF = 10, 50, 2000   # pair each peak with the next 10, within 500 ms and ±2 kHz
TONAL_HZ = 63             # within ±2 FFT bins counts as "same pitch"
FEATS = ["peaks/s", "median peak Hz", "share 200–3500 Hz", "flat-pair share"]


def constellation(a: np.ndarray):
    """(frame_idx, freq_bin, level_db) of spectrogram peaks, sorted by time."""
    S = frame_spectra(a, N_FFT, HOP_S).T                # (freq, time), dB
    S[~BAND] = -200                                      # DC/Nyquist edges otherwise read as peaks
    thresh = np.percentile(S[BAND], TOP_PCT)
    is_peak = (S == maximum_filter(S, size=NEIGH, mode="constant", cval=-200)) & (S > thresh)
    f, t = np.nonzero(is_peak)
    order = np.argsort(t, kind="stable")
    return t[order], f[order], S[f[order], t[order]]


def mfcc(a: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """(coef, frames) MFCCs on the 10 ms grid: power spectrum → 40 mel filters → log → DCT."""
    n = (len(a) - N_FFT) // HOP_S
    idx = np.arange(N_FFT)[None, :] + HOP_S * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(a[idx] * np.hanning(N_FFT), axis=1)) ** 2
    return dct(np.log(P @ MEL_FB.T + 1e-10), type=2, axis=1, norm="ortho")[:, :n_mfcc].T


def find_peaks(ds: Dataset, clips) -> dict[str, pd.DataFrame]:
    peaks = {}
    for v in clips:
        t, f, lv = constellation(ds.read(v))
        c = ds.labels(v)[0]
        peaks[v] = pd.DataFrame({"t": t, "f": f, "hz": FREQS[f], "db": lv,
                                 "label": np.array(CONDITIONS + ["IGNORED"])[c[np.minimum(t, N_FRAMES - 1)]]})
    return peaks


def maps(r: Report, labels, peaks):
    r.h("8.1 What the maps look like")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    win = 500
    for ax, lab in zip(axes, CONDITIONS):
        cand = labels[(labels.label == lab) & labels.video.isin(peaks) & (labels.dur >= 5)]
        if cand.empty:
            ax.set_title(f"{SHORT[lab]}: no 5 s segment"); continue
        row = cand.loc[cand.dur.idxmax()]
        s = int(round((row.start - CLIP_START) / HOP))
        p = peaks[row.video]; p = p[(p.t >= s) & (p.t < s + win)]
        ax.scatter((p.t - s) / 100, p.hz, s=7, color=COLORS[lab], linewidths=0)
        ax.set_title(f"{SHORT[lab]} · {len(p) / 5:.0f} peaks/s")
        ax.set_xlabel("s"); ax.set_xlim(0, 5); ax.set_ylim(0, 8000)
    axes[0].set_ylabel("Hz")
    fig.tight_layout()
    r.fig(fig, "maps", "Five seconds of peaks for each label")


def density(r: Report, labels, peaks, allpk):
    r.h("8.2 Peak density and frequency placement")
    rows = []
    for v, p in peaks.items():
        for row in labels[(labels.video == v) & (labels.dur >= 1)].itertuples():
            a, b = (row.start - CLIP_START) / HOP, (row.end - CLIP_START) / HOP
            sel = p[(p.t >= a) & (p.t < b)]
            rows.append((row.label, len(sel) / row.dur, sel.hz.median() if len(sel) else np.nan))
    dens = pd.DataFrame(rows, columns=["label", "peaks_per_s", "median_hz"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.2))
    for lab in CONDITIONS:
        d = dens[dens.label == lab]
        axes[0].hist(d.peaks_per_s, bins=np.linspace(0, dens.peaks_per_s.quantile(.99), 30), density=True,
                     histtype="step", lw=2, color=COLORS[lab], label=SHORT[lab])
        axes[1].hist(allpk.loc[allpk.label == lab, "hz"], bins=np.linspace(0, 8000, 65), density=True,
                     histtype="step", lw=2, color=COLORS[lab], label=SHORT[lab])
    axes[0].set_xlabel("peaks per second (per segment)"); axes[0].set_ylabel("density"); axes[0].set_title("Peak density")
    axes[1].set_xlabel("peak frequency (Hz)"); axes[1].set_title("Where peaks sit in frequency")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    r.fig(fig, "density", "Peak density and frequency")
    r.table(dens.groupby("label")[["peaks_per_s", "median_hz"]].median().reindex(CONDITIONS), default="{:.1f}")


def pair_patterns(r: Report, peaks):
    r.h("8.3 Pair patterns (Δt, Δf)")

    def pairs(p):
        t, hz, lab = p.t.values, p.hz.values, p.label.values
        out = []
        for k in range(1, FANOUT + 1):
            dt, df = t[k:] - t[:-k], hz[k:] - hz[:-k]
            ok = (dt > 0) & (dt <= MAX_DT) & (np.abs(df) <= MAX_DF) & (lab[k:] == lab[:-k])
            out.append(pd.DataFrame({"dt": dt[ok] * 10, "df": df[ok], "label": lab[:-k][ok]}))
        return pd.concat(out)

    pr = pd.concat([pairs(p) for p in peaks.values()])
    pr = pr[pr.label != "IGNORED"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), sharey=True)
    for ax, lab in zip(axes, CONDITIONS):
        d = pr[pr.label == lab]
        H, xe, ye = np.histogram2d(d.dt, d.df, bins=[np.arange(0, 510, 10), np.linspace(-MAX_DF, MAX_DF, 61)], density=True)
        ax.imshow(np.log10(H.T + 1e-9), origin="lower", aspect="auto", cmap="Blues",
                  extent=[xe[0], xe[-1], ye[0], ye[-1]], vmin=-8.5, vmax=-5)
        ax.set_title(SHORT[lab]); ax.set_xlabel("Δt (ms)"); ax.grid(False)
    axes[0].set_ylabel("Δf (Hz)")
    fig.tight_layout()
    r.fig(fig, "pairs", "Pair geometry by label")

    stats = pr.groupby("label").apply(lambda d: pd.Series({
        "pairs": len(d),
        "flat share (|Δf|<63 Hz)": (d.df.abs() < TONAL_HZ).mean(),
        "median |Δf| Hz": d.df.abs().median(),
        "median Δt ms": d.dt.median(),
        "rising share (Δf>0)": (d.df > TONAL_HZ).mean(),
    }), include_groups=False).reindex(CONDITIONS)
    r.table(stats, fmt={"pairs": "{:,.0f}"})

    fig, ax = plt.subplots(figsize=(9, 3))
    for lab in CONDITIONS:
        d = pr[pr.label == lab]
        g = d.assign(flat=d.df.abs() < TONAL_HZ).groupby(pd.cut(d.dt, np.arange(0, 510, 20)), observed=True).flat.mean()
        ax.plot([i.mid for i in g.index], g.values, color=COLORS[lab], lw=2, marker="o", ms=4, label=SHORT[lab])
    ax.set_xlabel("Δt between paired peaks (ms)"); ax.set_ylabel("share with |Δf| < 63 Hz")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.legend(frameon=False, ncol=4); ax.set_title("Tonal persistence: same-pitch pairs by time gap")
    r.fig(fig, "tonal_persistence", "Same-pitch pairs by time gap")


def per_second_features(ds: Dataset, peaks) -> pd.DataFrame:
    """One row per labelled second: four constellation features, majority label, video, second."""
    rows = []
    for v, p in peaks.items():
        c = ds.labels(v)[0].reshape(-1, 100)
        p = p.assign(sec=p.t // 100)
        t, hz = p.t.values, p.hz.values
        flat_ct = np.zeros(c.shape[0]); pair_ct = np.zeros(c.shape[0])
        for k in range(1, FANOUT + 1):
            dt, df = t[k:] - t[:-k], hz[k:] - hz[:-k]
            ok = (dt <= MAX_DT) & (np.abs(df) <= MAX_DF)
            s = np.minimum(t[:-k][ok] // 100, c.shape[0] - 1)
            np.add.at(pair_ct, s, 1); np.add.at(flat_ct, s, (np.abs(df[ok]) < TONAL_HZ))
        g = p.groupby("sec")
        secs = range(c.shape[0])
        feat = pd.DataFrame({
            "peaks/s": g.size().reindex(secs, fill_value=0).values,
            "median peak Hz": g.hz.median().reindex(secs).values,
            "share 200–3500 Hz": g.hz.apply(lambda h: ((h > 200) & (h < 3500)).mean()).reindex(secs).values,
            "flat-pair share": flat_ct / np.maximum(pair_ct, 1),
        })
        # majority label of the second; drop seconds that are mostly unlabelled
        feat["cond"] = [np.bincount(row[row >= 0], minlength=4).argmax() if (row >= 0).mean() > .5 else -1 for row in c]
        feat["video"] = v; feat["sec"] = np.arange(len(feat))
        rows.append(feat)
    # Seconds with no peaks have no median/share; fill 0 rather than drop them (they're mostly silence).
    return pd.concat(rows, ignore_index=True).fillna(0).query("cond >= 0").reset_index(drop=True)


def single_feature_aucs(r: Report, F: pd.DataFrame):
    r.h("8.4 Do constellation patterns alone detect speech?")
    y = (F.cond > 0).astype(int)
    res = {}
    for col in FEATS:
        auc = roc_auc_score(y, F[col])
        res[col] = {"ROC-AUC": max(auc, 1 - auc), "higher means": "speech" if auc >= .5 else "non-speech"}
        for ci, name in enumerate(CONDITIONS[1:], 1):
            m = F.cond.isin([0, ci])
            res[col][f"AUC {SHORT[name]}"] = flipped_auc(F.cond[m] == ci, F[col][m])
    r.table(pd.DataFrame(res).T)


def add_context_and_mfcc(ds: Dataset, F: pd.DataFrame):
    """Neighbour-second context for the constellation features, plus per-second MFCC mean/std and context."""
    F = F.sort_values(["video", "sec"]).reset_index(drop=True)
    ctx = []
    for col in FEATS:
        for lag, tag in [(1, "prev"), (-1, "next")]:
            F[f"{col} ({tag})"] = F.groupby("video")[col].shift(lag).fillna(0)
            ctx.append(f"{col} ({tag})")
    rows = []
    for v in F.video.unique():
        M = mfcc(ds.read(v))[:, :N_FRAMES]
        M = M[:, : M.shape[1] // 100 * 100].reshape(13, -1, 100)
        d = pd.DataFrame(M.mean(2).T, columns=[f"mfcc{i}" for i in range(13)])
        d[[f"mfcc{i} std" for i in range(13)]] = M.std(2).T
        d["video"], d["sec"] = v, np.arange(len(d))
        rows.append(d)
    F = F.merge(pd.concat(rows), on=["video", "sec"], how="left").sort_values(["video", "sec"]).reset_index(drop=True)
    mf = [f"mfcc{i}" for i in range(13)] + [f"mfcc{i} std" for i in range(13)]
    mf_ctx = []
    for i in range(13):
        for lag, tag in [(1, "prev"), (-1, "next")]:
            F[f"mfcc{i} ({tag})"] = F.groupby("video")[f"mfcc{i}"].shift(lag)
            mf_ctx.append(f"mfcc{i} ({tag})")
    F[mf_ctx] = F[mf_ctx].fillna(F[[c.split(" ")[0] for c in mf_ctx]].set_axis(mf_ctx, axis=1))
    return F, ctx, mf, mf_ctx


def make_gb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)


def probe(r: Report, ds: Dataset, F: pd.DataFrame):
    r.h("8.5 Combining the features: a per-second probe")
    F, ctx, mf, mf_ctx = add_context_and_mfcc(ds, F)
    y = (F.cond > 0).astype(int).values
    groups = F.video.values
    models = {
        "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), FEATS),
        "Gradient boosting": (make_gb(), FEATS),
        "Gradient boosting + context": (make_gb(), FEATS + ctx),
        "MFCC only + context (GB)": (make_gb(), mf + mf_ctx),
        "Constellation + MFCC + context (GB)": (make_gb(), FEATS + ctx + mf + mf_ctx),
    }
    oof = {}
    for name, (model, cols) in models.items():
        pred = np.zeros(len(F))
        for tr, te in GroupKFold(n_splits=5).split(F, y, groups):
            model.fit(F.loc[tr, cols], y[tr])
            pred[te] = model.predict_proba(F.loc[te, cols])[:, 1]
        oof[name] = pred
    r.p(f"{len(F):,} seconds from {F.video.nunique()} movies, {y.mean():.1%} speech. 5-fold, grouped by movie.")

    # Existing VADs on the same seconds: mean of their 10 ms probabilities within each second.
    vads = {}
    for m in BENCH_VADS:
        probs = cached_probs(m, F.video.unique())
        if probs is not None:
            per_sec = {v: p[:N_FRAMES].reshape(-1, 100).mean(1) for v, p in probs.items()}
            vads[f"{m} (benchmark VAD)"] = np.array([per_sec[v][s] for v, s in zip(F.video, F.sec)])

    def auc_row(p):
        row = {"ROC-AUC": roc_auc_score(y, p)}
        for ci, name in enumerate(CONDITIONS[1:], 1):
            m = F.cond.isin([0, ci]).values
            row[f"AUC {SHORT[name]}"] = roc_auc_score(F.cond[m] == ci, p[m])
        return row

    best = max(FEATS, key=lambda c: abs(roc_auc_score(y, F[c]) - .5))
    sign = 1 if roc_auc_score(y, F[best]) >= .5 else -1
    rows = {f"best single feature ({best})": auc_row(sign * F[best].values)}
    rows |= {name: auc_row(p) for name, p in oof.items()}
    rows |= {name: auc_row(p) for name, p in vads.items()}
    cmp = pd.DataFrame(rows).T
    r.table(cmp)

    order = cmp["ROC-AUC"].sort_values()
    kind = lambda n: "Benchmark VAD" if "benchmark VAD" in n else ("Uses MFCCs" if "MFCC" in n else "Constellation only")
    kc = {"Constellation only": "#2a78d6", "Uses MFCCs": "#eb6834", "Benchmark VAD": "#a3a29d"}
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 0.8))
    ax.barh(range(len(order)), order.values, color=[kc[kind(n)] for n in order.index], height=0.6)
    ax.legend(handles=[Patch(color=c, label=k) for k, c in kc.items()], frameon=False, loc="lower right")
    for i, v in enumerate(order.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(range(len(order)), order.index); ax.set_xlim(0.5, 1.0); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC-AUC per second (held-out movies)")
    ax.set_title("Per-second speech detection, same seconds, held-out movies")
    r.fig(fig, "probe", "Per-second probe vs benchmark VADs")

    # What the constellation-only model leans on, and how much each family carries in the combined model.
    tr, te = next(GroupKFold(n_splits=5).split(F, y, groups))
    gb = make_gb().fit(F.loc[tr, FEATS], y[tr])
    imp = permutation_importance(gb, F.loc[te, FEATS], y[te], scoring="roc_auc", n_repeats=5, random_state=0)
    r.p("AUC lost when each constellation feature is shuffled (one held-out fold):")
    r.table(pd.Series(imp.importances_mean, index=FEATS).sort_values(ascending=False).to_frame("AUC lost"))

    every = FEATS + ctx + mf + mf_ctx
    full = make_gb().fit(F.loc[tr, every], y[tr])
    Xte = F.loc[te, every].reset_index(drop=True)
    base = roc_auc_score(y[te], full.predict_proba(Xte)[:, 1])
    rng = np.random.default_rng(0)
    drop = {}
    for name, cols in {"constellation (+context)": FEATS + ctx, "MFCC (+context)": mf + mf_ctx}.items():
        losses = []
        for _ in range(5):
            X = Xte.copy(); X[cols] = X[cols].values[rng.permutation(len(X))]
            losses.append(base - roc_auc_score(y[te], full.predict_proba(X)[:, 1]))
        drop[name] = np.mean(losses)
    r.p(f"Combined model, held-out fold AUC {base:.3f}. AUC lost when a whole family is shuffled:")
    r.table(pd.Series(drop).to_frame("AUC lost"))


def main():
    r = Report("constellation", "Spectral-peak constellations as speech cues")
    ds = Dataset(paths.DATA)
    labels = load_label_table(paths.DATA / "labels.csv")
    clips = ds.sample()
    peaks = find_peaks(ds, clips)
    allpk = pd.concat(peaks, names=["video"]).reset_index(level=0)
    r.p(f"{len(allpk):,} peaks from {len(clips)} clips (every 8th full-length clip).")
    maps(r, labels, peaks)
    density(r, labels, peaks, allpk)
    pair_patterns(r, peaks)
    F = per_second_features(ds, peaks)
    single_feature_aucs(r, F)
    probe(r, ds, F)
    r.write()
