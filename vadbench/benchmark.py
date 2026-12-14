"""Score every model on AVA-Speech and write results/results.md and results/results.json."""
import json
import time

import numpy as np

from . import paths
from .data import Dataset
from .metrics import score
from .models import DERIVED, LATENCY_MS, MODELS, _to_grid, cross_validated
from .smoothing import hmm_filter, native_chunks
from .data import N_FRAMES


def build_derived(name: str, vids: list[str], n_frames: int = N_FRAMES):
    """Cache a derived (HMM-smoothed) model's outputs from its base model's cache, all clips at once."""
    base, chunk_s, switch = DERIVED[name]
    missing = [v for v in vids if not (paths.CACHE / base / f"{v}.npy").exists()]
    if missing:
        raise SystemExit(f"{name} needs {base} outputs first ({len(missing)} clips missing)")
    native = np.stack([native_chunks(np.load(paths.CACHE / base / f"{v}.npy"), chunk_s) for v in vids], axis=1)
    smooth = hmm_filter(native, switch)
    (paths.CACHE / name).mkdir(parents=True, exist_ok=True)
    for j, v in enumerate(vids):
        np.save(paths.CACHE / name / f"{v}.npy", _to_grid(smooth[:, j], chunk_s, n_frames))


def run(model_names: list[str], limit: int | None = None, threshold: float = 0.5):
    ds = Dataset(paths.DATA)
    vids = ds.videos[:limit]
    labels = {v: ds.labels(v, trim_to_audio=True) for v in vids}   # a few mirror clips are shorter than 15 min
    total_s = sum(min(ds.duration(v), N_FRAMES / 100) for v in vids)
    print(f"{len(vids)} clips, {total_s / 3600:.1f} h of audio")
    summary = {}

    for name in model_names:
        cached = all((paths.CACHE / name / f"{v}.npy").exists() for v in vids)
        if name in DERIVED:
            base = DERIVED[name][0]
            if not cached and not all((paths.CACHE / base / f"{v}.npy").exists() for v in vids):
                print(f"  {name}: skipped ({base} outputs not available yet)")
                continue
            if not cached:
                build_derived(name, vids)
            fn = None
        elif MODELS[name] is cross_validated and not cached:
            print(f"  {name}: skipped (run `vadbench train {name}` first)")
            continue
        else:
            fn = MODELS[name]
        (paths.CACHE / name).mkdir(parents=True, exist_ok=True)
        all_p, all_t, all_c, per_clip = [], [], [], {}
        t0, audio_s = time.time(), 0.0
        for i, v in enumerate(vids, 1):
            cache = paths.CACHE / name / f"{v}.npy"
            if cache.exists():
                p = np.load(cache)
            else:
                wav = ds.read(v)
                audio_s += len(wav) / 16000
                p = fn(wav, N_FRAMES)
                np.save(cache, p)
            cond, target = labels[v]
            all_p.append(p); all_t.append(target); all_c.append(cond)
            per_clip[v] = score(p, target, cond, threshold)["roc_auc"]
            print(f"\r  {name}: {i}/{len(vids)}", end="", flush=True)
        elapsed = time.time() - t0
        res = score(np.concatenate(all_p), np.concatenate(all_t), np.concatenate(all_c), threshold)
        if audio_s:
            res["realtime_factor"] = elapsed / audio_s
        res["latency_ms"] = LATENCY_MS.get(name, float("nan"))
        res["per_clip_roc_auc"] = per_clip
        summary[name] = res
        print(f"\r  {name}: AUC {res['roc_auc']:.3f}  F1 {res['f1@0.5']:.3f}")

    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / "results.json").write_text(json.dumps(summary, indent=2))
    report = render_table(summary, len(vids))
    (paths.RESULTS / "results.md").write_text(report)
    print("\n" + report)


def render_table(summary: dict, n_clips: int) -> str:
    cols = [
        ("latency ms", "latency_ms"), ("ROC-AUC", "roc_auc"), ("F1@0.5", "f1@0.5"), ("best F1", "best_f1"),
        ("P@0.5", "precision@0.5"), ("R@0.5", "recall@0.5"), ("FPR@0.5", "fpr@0.5"),
    ]
    cond_cols = [("Clean", "CLEAN_SPEECH"), ("+Music", "SPEECH_WITH_MUSIC"), ("+Noise", "SPEECH_WITH_NOISE")]
    lines = [f"# AVA-Speech VAD results ({n_clips} clips)\n", "## Overall (10 ms frames)\n",
             "| model | " + " | ".join(c for c, _ in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for m, r in summary.items():
        lines.append(f"| {m} | " + " | ".join(f"{r[k]:.0f}" if k == "latency_ms" else f"{r[k]:.3f}" for _, k in cols) + " |")

    ev = [("FPR used", "event_fpr", "{:.1%}"), ("onset latency median ms", "onset_latency_ms_median", "{:.0f}"),
          ("onset latency p90 ms", "onset_latency_ms_p90", "{:.0f}"),
          ("first 200 ms clipped", "onset_clipped_frac", "{:.1%}"),
          ("segments missed", "missed_segments_frac", "{:.1%}"),
          ("hangover median ms", "hangover_ms_median", "{:.0f}"),
          ("false triggers / min", "false_triggers_per_min", "{:.1f}")]
    lines += ["", "## Boundaries (each model at <= 5% frame false-positive rate, or its strictest point if it cannot reach that)\n",
              "| model | " + " | ".join(c for c, _, _ in ev) + " |", "|---|" + "---:|" * len(ev)]
    for m, r in summary.items():
        lines.append(f"| {m} | " + " | ".join(f.format(r[k]) for _, k, f in ev) + " |")

    for title, key in [("ROC-AUC by condition (speech type vs. NO_SPEECH)", "roc_auc"),
                       ("TPR at FPR = 0.315 (AVA-Speech paper metric)", "tpr@fpr0.315"),
                       ("Recall at threshold 0.5", "recall@0.5")]:
        lines += ["", f"## {title}\n", "| model | " + " | ".join(c for c, _ in cond_cols) + " |",
                  "|---|" + "---:|" * len(cond_cols)]
        for m, r in summary.items():
            lines.append(f"| {m} | " + " | ".join(f"{r.get(f'{c}/{key}', float('nan')):.3f}" for _, c in cond_cols) + " |")
    return "\n".join(lines) + "\n"
