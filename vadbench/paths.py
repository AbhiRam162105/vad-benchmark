"""Where data, cached model outputs and reports live. Defaults to the current directory; override with VADBENCH_ROOT."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("VADBENCH_ROOT", Path.cwd())).resolve()
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = RESULTS / "probs"          # P(speech) per 10 ms frame, one .npy per model and clip
MODELS = RESULTS / "models"        # final trained models for live use
ANALYSIS = RESULTS / "analysis"    # markdown reports from `vadbench analyze`
FIGURES = RESULTS / "figures"
