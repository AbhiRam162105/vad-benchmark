"""Sensitivity of HMM smoothing to its switch probability, for chunk-rate models in the cache."""
import numpy as np

from . import paths
from .data import N_FRAMES, Dataset
from .metrics import score
from .models import _to_grid
from .smoothing import hmm_filter, native_chunks

SWITCHES = [None, 0.002, 0.008, 0.03, 0.1]
COLS = [("ROC-AUC", "roc_auc", "{:.3f}"), ("onset ms", "onset_latency_ms_median", "{:.0f}"),
        ("first 200 ms clipped", "onset_clipped_frac", "{:.1%}"), ("segments missed", "missed_segments_frac", "{:.1%}"),
        ("hangover ms", "hangover_ms_median", "{:.0f}"), ("false triggers/min", "false_triggers_per_min", "{:.1f}")]


def main(models: list[str]):
    ds = Dataset(paths.DATA)
    vids = ds.videos
    labels = [ds.labels(v, trim_to_audio=True) for v in vids]
    C = np.concatenate([c for c, _ in labels])
    T = np.concatenate([t for _, t in labels])

    lines = ["| model | switch prob / 32 ms | " + " | ".join(c for c, _, _ in COLS) + " |",
             "|---|---:|" + "---:|" * len(COLS)]
    for m in models:
        grid = [np.load(paths.CACHE / m / f"{v}.npy") for v in vids]
        native = np.stack([native_chunks(g, 0.032) for g in grid], axis=1)
        for sw in SWITCHES:
            p = np.concatenate(grid) if sw is None else np.concatenate(
                [_to_grid(col, 0.032, N_FRAMES) for col in hmm_filter(native, sw).T])
            r = score(p, T, C)
            lines.append(f"| {m} | {'raw' if sw is None else sw} | " + " | ".join(f.format(r[k]) for _, k, f in COLS) + " |")
            print(lines[-1], flush=True)
    out = paths.RESULTS / "smoothing_sweep.md"
    out.write_text(f"# HMM smoothing sweep (all {len(vids)} clips, 5% FPR operating point)\n\n" + "\n".join(lines) + "\n")
    print(f"wrote {out}")
