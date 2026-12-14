"""Shared plotting style, report writing and scoring helpers for the analysis studies."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import paths
from ..data import CONDITIONS
from ..metrics import score
from ..models import LATENCY_MS

# One fixed colour per label, used in every chart. NO_SPEECH is neutral grey.
COLORS = {"NO_SPEECH": "#a3a29d", "CLEAN_SPEECH": "#2a78d6",
          "SPEECH_WITH_MUSIC": "#eb6834", "SPEECH_WITH_NOISE": "#1baf7a"}
SHORT = {"NO_SPEECH": "No speech", "CLEAN_SPEECH": "Clean", "SPEECH_WITH_MUSIC": "+Music", "SPEECH_WITH_NOISE": "+Noise"}
SPEECH = CONDITIONS[1:]
BENCH_VADS = ["silero", "webrtc_3", "energy"]

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "text.color": "#0b0b0b", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 110, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})


def md_table(df: pd.DataFrame, fmt: dict | None = None, default: str = "{:.3f}") -> str:
    """Render a DataFrame as a markdown table. fmt maps column -> format string."""
    fmt = fmt or {}

    def cell(col, v):
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)) and col not in fmt:
            return f"{v:,}"
        try:
            return fmt.get(col, default).format(v)
        except (ValueError, TypeError):
            return str(v)

    head = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    rule = "|---|" + "---:|" * len(df.columns)
    rows = ["| " + " | ".join([str(i)] + [cell(c, df.loc[i, c]) for c in df.columns]) + " |" for i in df.index]
    return "\n".join([head, rule, *rows])


class Report:
    """Collects markdown and figures for one study; writes results/analysis/<name>.md."""

    def __init__(self, name: str, title: str):
        self.name, self.parts = name, [f"# {title}\n"]
        self.fig_dir = paths.FIGURES / name
        self.fig_dir.mkdir(parents=True, exist_ok=True)

    def h(self, text: str):
        self.parts.append(f"\n## {text}\n")

    def p(self, text: str):
        self.parts.append(text.strip() + "\n")
        print(text.strip(), flush=True)

    def table(self, df: pd.DataFrame, **kw):
        self.parts.append(md_table(df, **kw) + "\n")
        print(md_table(df, **kw), flush=True)

    def fig(self, fig, name: str, caption: str = ""):
        fig.savefig(self.fig_dir / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        rel = Path("..") / "figures" / self.name / f"{name}.png"
        self.parts.append(f"![{caption or name}]({rel.as_posix()})\n")

    def write(self):
        paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
        out = paths.ANALYSIS / f"{self.name}.md"
        out.write_text("\n".join(self.parts))
        print(f"wrote {out}")


def flipped_auc(y, x) -> float:
    """ROC-AUC with the sign chosen so it is >= 0.5 (direction-free strength of a single feature)."""
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def cached_probs(model: str, videos) -> dict | None:
    """A benchmark model's cached 10 ms outputs for these videos, or None if any are missing."""
    files = {v: paths.CACHE / model / f"{v}.npy" for v in videos}
    if not all(f.exists() for f in files.values()):
        print(f"skipping {model}: benchmark outputs not available for all {len(files)} movies")
        return None
    return {v: np.load(f) for v, f in files.items()}


def score_systems(systems: dict, videos, T, C) -> pd.DataFrame:
    """Benchmark metrics for {name: (probs per video, latency ms)} on the same concatenated frames."""
    rows = {}
    for name, (probs, lat) in systems.items():
        r = score(np.concatenate([probs[v] for v in videos]), T, C)
        rows[name] = {"latency ms": lat, "ROC-AUC": r["roc_auc"],
                      "AUC Clean": r["CLEAN_SPEECH/roc_auc"], "AUC +Music": r["SPEECH_WITH_MUSIC/roc_auc"],
                      "AUC +Noise": r["SPEECH_WITH_NOISE/roc_auc"], "FPR used": r["event_fpr"],
                      "onset ms (median)": r["onset_latency_ms_median"], "onset ms (p90)": r["onset_latency_ms_p90"],
                      "first 200 ms clipped": r["onset_clipped_frac"], "segments missed": r["missed_segments_frac"],
                      "hangover ms": r["hangover_ms_median"], "false triggers/min": r["false_triggers_per_min"]}
    return pd.DataFrame(rows).T


SYSTEM_FMT = ({c: "{:.3f}" for c in ["ROC-AUC", "AUC Clean", "AUC +Music", "AUC +Noise"]}
              | {c: "{:.1%}" for c in ["FPR used", "first 200 ms clipped", "segments missed"]}
              | {c: "{:.0f}" for c in ["latency ms", "onset ms (median)", "onset ms (p90)", "hangover ms"]}
              | {"false triggers/min": "{:.1f}"})


def add_bench_vads(systems: dict, videos):
    for m in BENCH_VADS:
        p = cached_probs(m, videos)
        if p is not None:
            systems[f"{m} (benchmark VAD)"] = (p, LATENCY_MS[m])
    return systems
