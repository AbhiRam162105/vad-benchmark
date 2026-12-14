"""vadbench: AVA-Speech VAD benchmark.

  vadbench fetch                              download all 160 clips from the Hugging Face mirror (4.6 GB)
  vadbench download [--limit N]               fetch labels + 15-min audio clips from the AVA bucket (slow fallback)
  vadbench run [--models a,b] [--limit N]     score models, write results/results.md and results.json
  vadbench train {mfcc_stream,gru}            cross-validated training; held-out outputs go to the cache
  vadbench sweep [model ...]                  HMM smoothing sweep, writes results/smoothing_sweep.md
  vadbench analyze {study|all}                feature studies, write results/analysis/ and results/figures/
"""
import argparse
import importlib

from . import paths
from .analysis import STUDIES
from .models import DERIVED, MODELS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vadbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the audio from the Hugging Face mirror")
    d = sub.add_parser("download", help="extract audio from the AVA S3 bucket with ffmpeg")
    d.add_argument("--limit", type=int)
    d.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("run", help="score models on the benchmark")
    r.add_argument("--models", default=",".join([*MODELS, *DERIVED]))
    r.add_argument("--limit", type=int)
    r.add_argument("--threshold", type=float, default=0.5)
    t = sub.add_parser("train", help="train a model with 5-fold cross-validation by movie")
    t.add_argument("model", choices=["mfcc_stream", "gru"])
    s = sub.add_parser("sweep", help="HMM smoothing sensitivity")
    s.add_argument("models", nargs="*", default=["silero", "mfcc_stream", "gru"])
    a = sub.add_parser("analyze", help="run a feature study")
    a.add_argument("study", choices=[*STUDIES, "all"])
    args = ap.parse_args(argv)

    if args.cmd == "fetch":
        from .data import fetch_mirror
        fetch_mirror(paths.DATA)
    elif args.cmd == "download":
        from .data import download
        download(paths.DATA, args.limit, args.workers)
    elif args.cmd == "run":
        from .benchmark import run
        run(args.models.split(","), args.limit, args.threshold)
    elif args.cmd == "train":
        importlib.import_module(f".train.{args.model}", __package__).main()
    elif args.cmd == "sweep":
        from .sweep import main as sweep
        sweep(args.models)
    else:
        for study in STUDIES if args.study == "all" else [args.study]:
            importlib.import_module(f".analysis.{study}", __package__).main()
