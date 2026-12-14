"""What the benchmark is evaluated on: label mix, segment lengths, per-movie composition, transitions,
position bias, frame-level class balance, and a check of the Hugging Face mirror against the official CSV."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .. import paths
from ..data import CLIP_DUR, CLIP_START, CONDITIONS, HOP, MIRROR_DIR, N_FRAMES, Dataset, frame_labels, load_segments
from .common import COLORS, SHORT, SPEECH, Report


def load_label_table(path) -> pd.DataFrame:
    labels = pd.read_csv(path, header=None, names=["video", "start", "end", "label"])
    labels["dur"] = labels.end - labels.start
    return labels


def overview(r: Report, labels: pd.DataFrame) -> pd.DataFrame:
    r.h("1. Overview")
    r.table(pd.Series({
        "movies": labels.video.nunique(),
        "labelled segments": len(labels),
        "total hours": round(labels.dur.sum() / 3600, 2),
        "clip window (s)": f"{labels.start.min():.0f}–{labels.end.max():.0f}",
        "unlabelled seconds (all clips)": round(labels.video.nunique() * CLIP_DUR - labels.dur.sum(), 1),
    }, dtype=object).to_frame("value"), default="{}")

    by_label = labels.groupby("label").agg(segments=("dur", "size"), hours=("dur", lambda d: d.sum() / 3600),
                                           median_seg_s=("dur", "median"), mean_seg_s=("dur", "mean")).reindex(CONDITIONS)
    by_label["share_of_time"] = by_label.hours / by_label.hours.sum()
    r.table(by_label, fmt={"share_of_time": "{:.1%}", "hours": "{:.2f}", "median_seg_s": "{:.2f}", "mean_seg_s": "{:.2f}"})

    fig, ax = plt.subplots(figsize=(8, 1.9))
    left = 0
    for lab in CONDITIONS:
        w = by_label.loc[lab, "share_of_time"]
        ax.barh(0, w, left=left, color=COLORS[lab], edgecolor="#fcfcfb", linewidth=2, height=0.6)
        ax.text(left + w / 2, 0, f"{SHORT[lab]}\n{w:.0%}", ha="center", va="center", fontsize=9,
                color="#0b0b0b" if lab != "CLEAN_SPEECH" else "white")
        left += w
    ax.set_xlim(0, 1); ax.set_yticks([]); ax.set_xticks([]); ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title(f"Share of labelled time · speech (any kind) = {by_label.loc[SPEECH, 'share_of_time'].sum():.0%}")
    r.fig(fig, "label_share", "Share of labelled time")
    return by_label


def mirror_check(r: Report, labels: pd.DataFrame):
    """Does the Hugging Face mirror's audio cover the clips, and do its JSON labels match the official CSV?"""
    import soundfile as sf
    mirror = paths.DATA / MIRROR_DIR
    wavs = sorted(mirror.glob("*/human_*_clip.wav"))
    if not wavs:
        return
    r.h("1b. Data source: the Hugging Face mirror")
    inv = pd.DataFrame([{"video": p.stem[len("human_"):-len("_clip")], "split": p.parent.name,
                         "duration_s": sf.info(p).duration, "MB": p.stat().st_size / 1e6} for p in wavs])
    official = set(labels.video)
    r.p(f"Mirror clips: {len(inv)} ({inv.MB.sum() / 1e3:.2f} GB). In official labels: {inv.video.isin(official).sum()}. "
        f"Missing from mirror: {len(official - set(inv.video))}.")
    short = inv[inv.duration_s < CLIP_DUR - 1]
    if len(short):
        r.p("Clips shorter than the 15-minute window: " + ", ".join(f"`{v}` ({d / 60:.0f} min)" for v, d in zip(short.video, short.duration_s)))

    segs = load_segments(paths.DATA / "labels.csv")
    rows = []
    for row in inv.itertuples():
        j = json.loads((mirror / row.split / f"human_{row.video}_clip.json").read_text())
        m = np.zeros(N_FRAMES, bool)
        for on, off in zip(j["onset"], j["offset"]):
            m[int(round(on / HOP)):int(round(off / HOP))] = True
        _, target = frame_labels(segs[row.video], N_FRAMES)
        valid = target >= 0
        valid[int(row.duration_s / HOP):] = False
        csv_speech = target[valid].astype(bool)
        n_csv = sum(1 for s, e, l in segs[row.video] if l != "NO_SPEECH" and (s - CLIP_START) < row.duration_s)
        rows.append({"agreement": (m[valid] == csv_speech).mean(), "json_segments": len(j["onset"]), "csv_speech_segments": n_csv})
    agree = pd.DataFrame(rows)
    same = (agree.json_segments == agree.csv_speech_segments).all()
    r.p(f"Frame agreement with the official CSV (binarised): median {agree.agreement.median():.2%}, worst {agree.agreement.min():.2%}. "
        f"Segments: JSON {agree.json_segments.sum():,} vs CSV speech {agree.csv_speech_segments.sum():,}. "
        + ("One-to-one: the JSON is the official CSV binarised, with the speech type dropped." if same
           else "Counts differ: the mirror merged or split some segments."))


def durations(r: Report, labels: pd.DataFrame):
    r.h("2. Segment durations")
    bins = np.logspace(np.log10(0.05), np.log10(labels.dur.max()), 45)
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
    for ax, lab in zip(axes, CONDITIONS):
        d = labels.loc[labels.label == lab, "dur"]
        ax.hist(d, bins=bins, color=COLORS[lab], edgecolor="#fcfcfb", linewidth=0.6)
        ax.axvline(d.median(), color="#0b0b0b", lw=1, ls="--")
        ax.set_xscale("log"); ax.set_title(f"{SHORT[lab]}  (median {d.median():.1f}s)")
        ax.set_xlabel("segment length (s)")
    axes[0].set_ylabel("segments")
    fig.tight_layout()
    r.fig(fig, "segment_durations", "Segment durations by label")
    q = labels.groupby("label").dur.describe(percentiles=[.1, .25, .5, .75, .9]).reindex(CONDITIONS)
    short = labels.assign(lt05=labels.dur < 0.5, lt1=labels.dur < 1.0).groupby("label")[["lt05", "lt1"]].mean().reindex(CONDITIONS)
    r.table(q.join(short.rename(columns={"lt05": "frac <0.5s", "lt1": "frac <1s"})), default="{:.2f}",
            fmt={"count": "{:.0f}"})


def composition(r: Report, labels: pd.DataFrame) -> pd.DataFrame:
    r.h("3. Per-movie composition")
    comp = (labels.pivot_table(index="video", columns="label", values="dur", aggfunc="sum", fill_value=0)
            .reindex(columns=CONDITIONS, fill_value=0))
    comp = comp.div(comp.sum(1), axis=0)
    comp["speech"] = comp[SPEECH].sum(1)
    comp = comp.sort_values("speech")

    fig, ax = plt.subplots(figsize=(13, 3.6))
    bottom = np.zeros(len(comp)); x = np.arange(len(comp))
    for lab in CONDITIONS:
        ax.bar(x, comp[lab], bottom=bottom, width=1.0, color=COLORS[lab], label=SHORT[lab], linewidth=0)
        bottom += comp[lab].values
    ax.set_xlim(-0.5, len(comp) - 0.5); ax.set_ylim(0, 1); ax.set_xticks([])
    ax.set_xlabel(f"{len(comp)} movies, sorted by speech share"); ax.set_ylabel("share of clip")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13), frameon=False)
    ax.set_title("Label mix per movie", pad=22); ax.grid(axis="x", visible=False)
    r.fig(fig, "per_movie_mix", "Label mix per movie")
    r.table(comp.speech.describe(percentiles=[.1, .5, .9]).to_frame("speech share per movie").T, default="{:.3f}",
            fmt={"count": "{:.0f}"})
    dominant = comp[SPEECH].idxmax(axis=1).map(SHORT).value_counts().to_frame("movies where this speech type dominates")
    r.table(dominant, default="{}")
    return comp


def transitions(r: Report, labels: pd.DataFrame):
    r.h("4. Transitions")
    labels = labels.sort_values(["video", "start"])
    nxt = labels.groupby("video").label.shift(-1)
    trans = pd.crosstab(labels.label, nxt, normalize="index").reindex(index=CONDITIONS, columns=CONDITIONS, fill_value=0)
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(trans.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), [SHORT[c] for c in CONDITIONS]); ax.set_yticks(range(4), [SHORT[c] for c in CONDITIONS])
    ax.set_xlabel("next segment"); ax.set_ylabel("current segment"); ax.grid(False)
    for i in range(4):
        for j in range(4):
            v = trans.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.55 else "#0b0b0b")
    ax.set_title("Transition probabilities")
    r.fig(fig, "transitions", "Transition probabilities")
    sp = labels.assign(sp=labels.label != "NO_SPEECH")
    changes = sp.groupby("video").sp.apply(lambda s: (s.values[1:] != s.values[:-1]).sum())
    minutes = CLIP_DUR / 60
    r.p(f"Speech/non-speech boundaries per minute: median {changes.median() / minutes:.1f}, "
        f"range {changes.min() / minutes:.1f}–{changes.max() / minutes:.1f}.")


def timeline_and_balance(r: Report, ds: Dataset):
    r.h("5. Speech across the clip timeline")
    cond_mat = np.stack([frame_labels(ds.segments[v], N_FRAMES)[0] for v in sorted(ds.segments)])
    per_sec = cond_mat.reshape(len(cond_mat), -1, 100)
    fig, ax = plt.subplots(figsize=(13, 2.8))
    t = np.arange(per_sec.shape[1]) / 60
    bottom = np.zeros(len(t))
    for ci, lab in enumerate(CONDITIONS[1:], 1):
        f = pd.Series((per_sec == ci).mean(axis=(0, 2))).rolling(15, center=True, min_periods=1).mean().values
        ax.fill_between(t, bottom, bottom + f, color=COLORS[lab], label=SHORT[lab], linewidth=0)
        bottom += f
    ax.set_xlim(0, 15); ax.set_ylim(0, 1); ax.set_xlabel("minute within clip (movie time 15:00–30:00)")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("movies with speech"); ax.legend(ncol=3, loc="upper right", frameon=False)
    ax.set_title("Speech by position in clip (15 s smoothing)")
    r.fig(fig, "timeline", "Speech by position in clip")

    r.h("6. What the benchmark actually scores (10 ms frames)")
    flat = cond_mat.ravel()
    counts = pd.Series({lab: int((flat == i).sum()) for i, lab in enumerate(CONDITIONS)})
    counts["IGNORED (unlabelled)"] = int((flat == -1).sum())
    tbl = counts.to_frame("frames")
    tbl["share"] = tbl.frames / tbl.frames.sum()
    r.table(tbl, fmt={"share": "{:.1%}"})
    pos, neg = counts[SPEECH].sum(), counts["NO_SPEECH"]
    rate = pos / (pos + neg)
    r.p(f"Binary target: {pos:,} speech vs {neg:,} non-speech frames, positive rate {rate:.1%}. "
        f"An always-speech classifier scores F1 = {2 * rate / (1 + rate):.3f} (the trivial floor).")


def main():
    r = Report("dataset", "AVA-Speech: the dataset")
    labels = load_label_table(paths.DATA / "labels.csv")
    ds = Dataset(paths.DATA)
    overview(r, labels)
    mirror_check(r, labels)
    durations(r, labels)
    composition(r, labels)
    transitions(r, labels)
    timeline_and_balance(r, ds)
    r.write()
