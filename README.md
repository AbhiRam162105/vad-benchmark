# vadbench: AVA-Speech VAD benchmark

[![tests](https://github.com/AbhiRam162105/vad-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/AbhiRam162105/vad-benchmark/actions/workflows/tests.yml)

A frame-level voice activity detection (VAD) benchmark on [AVA-Speech](https://research.google.com/ava/download.html#ava_speech_download):
160 movie clips × 15 min (≈40 h), densely labelled `NO_SPEECH` / `CLEAN_SPEECH` / `SPEECH_WITH_MUSIC` / `SPEECH_WITH_NOISE`.

Besides the usual frame scores, it measures what a voice agent feels at speech boundaries: how late speech
is detected, how much of each word's first 200 ms is clipped, and how often the detector fires on nothing.

![A 190 ms start delay turns "hey" into "ey"](docs/img/clipped-onset.png)

## Results

All 160 clips, 10 ms frames. `mfcc_stream` and `gru` are trained here and scored with 5-fold
cross-validation grouped by movie, so no clip is scored by a model that trained on it.

![ROC-AUC on all 160 movies: gru 0.932, Silero 0.921, mfcc_stream 0.912](docs/img/leaderboard.png)

| model | params | latency ms | ROC-AUC | F1@0.5 | start delay ms (median) | first 200 ms clipped | false triggers / min |
|---|---:|---:|---:|---:|---:|---:|---:|
| energy | – | 10 | 0.723 | 0.509 | 170 | 83.8% | 41.2 |
| WebRTC (mode 3) | – | 30 | 0.692 | 0.727 | 160 | 66.9% | 43.3 |
| Silero v5 | – | 32 | 0.921 | 0.830 | 150 | 72.3% | 10.2 |
| mfcc_stream (ours) | – | 32 | 0.912 | 0.837 | 200 | 84.5% | 18.6 |
| **gru (ours)** | ~45k | 32 | **0.932** | **0.862** | 190 | 83.2% | 9.8 |
| Silero + HMM | – | 32 | 0.923 | 0.834 | 210 | 87.2% | 1.9 |
| gru + HMM | ~45k | 32 | 0.928 | 0.852 | 280 | 94.4% | 4.9 |

Boundary columns are measured at a 5% frame false-alarm rate (WebRTC can't get that low; it runs at 39.7%).
Full tables, including per-condition scores: [`results/results.md`](results/results.md) and
[`results/smoothing_sweep.md`](results/smoothing_sweep.md).

**Reading it:** the small GRU scores above Silero overall and in every condition, but it detects speech
later and clips more word starts. It also trained on movie audio, which Silero never saw. HMM smoothing
cuts false triggers sharply and makes clipping worse. Whatever the detector, a voice agent should keep
~300 ms of audio before each detected start. More in [`docs/findings.md`](docs/findings.md).

![Start delay, clipped onsets and false triggers at a 5% false-alarm rate](docs/img/boundaries.png)

![HMM smoothing trades false triggers for clipped onsets](docs/img/smoothing.png)

## Setup

You need git, Python 3.11 or 3.12 and about 6 GB of free disk (4.6 GB of audio). Every platform uses
[uv](https://docs.astral.sh/uv/) for the environment; plain `python -m venv` + `pip` works too.

### macOS

```bash
brew install uv                    # or: curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/AbhiRam162105/vad-benchmark.git
cd vad-benchmark
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,data]"
pytest                             # 13 tests, ~30 s, no data needed
```

### Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/AbhiRam162105/vad-benchmark.git
cd vad-benchmark
uv venv --python 3.12 .venv
source .venv/bin/activate
# CPU-only PyTorch: skips the ~2 GB CUDA build. Drop this line if you want GPU support.
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev,data]"
pytest
```

### Windows (PowerShell)

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/AbhiRam162105/vad-benchmark.git
cd vad-benchmark
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev,data]"
pytest
```

If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

The rest of this README assumes the environment is active (`vadbench` on your PATH); commands are the same on every platform.

### Get the audio

```bash
vadbench fetch                     # all 160 clips from the Hugging Face mirror, 16 kHz wav, 4.6 GB, resumable
```

This uses the [`nccratliri/vad-human-ava-speech`](https://huggingface.co/datasets/nccratliri/vad-human-ava-speech) mirror
and also fetches the official labels to `data/labels.csv`. Two mirror clips (`xO4ABy2iOQA`, `y7ncweROe9U`) are only
5 min long; the benchmark ignores their missing frames. The mirror's labels are the official CSV binarised, so the
official CSV stays the ground truth (the `dataset` study checks they agree on every frame).

Fallback: `vadbench download` extracts seconds 900–1800 of each movie from the AVA S3 bucket into `data/audio/`.
It is much slower and needs ffmpeg on your PATH:
`brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Debian/Ubuntu), `winget install Gyan.FFmpeg` (Windows).

## Usage

```bash
vadbench run                          # all models → results/results.md, results/results.json
vadbench run --models silero --limit 10
vadbench train gru                    # or mfcc_stream; writes held-out outputs to the cache
vadbench sweep silero gru             # HMM smoothing sensitivity → results/smoothing_sweep.md
vadbench analyze all                  # feature studies → results/analysis/*.md, results/figures/
pytest                                # streaming parity, causality, metrics, smoothing, saved models
```

Model outputs are cached in `results/probs/<model>/`; delete that folder to re-score a model.
Set `VADBENCH_ROOT` to run from another directory.

## Feature studies

| study | question |
|---|---|
| `dataset` | Label mix, segment lengths, per-movie composition, transitions, class balance; mirror vs official labels |
| `acoustics` | Does loudness or spectral shape separate the labels? |
| `constellation` | Do Shazam-style spectral-peak maps detect speech, alone or on top of MFCCs? (per-second probe) |
| `lookahead` | A causal 10 ms classifier: what does 0, 50 or 200 ms of look-ahead buy? |
| `peak_tracking` | Tracking the strongest peak every 1 ms: how precise is it, and does it help? |

Each study writes a report to `results/analysis/` and its figures to `results/figures/`. A few of them (the classifier studies use 20 movies, cross-validated by movie):

**Look-ahead is the cleanest lever on clipped onsets.** Waiting 200 ms for future audio lifts ROC-AUC from 0.869 to 0.913
and cuts the share of clipped word starts from about 91% to 51%, at the cost of 200 ms of latency.

![ROC-AUC and clipped onsets vs look-ahead](results/figures/lookahead/tradeoff.png)

**Spectral-peak maps see speech, but MFCCs already know it.** Clean speech, speech over music and speech over noise all
leave dense peak maps; silence leaves a sparse one. In a per-second probe, peaks alone reach 0.820 ROC-AUC, but adding
them to MFCCs only moves 0.918 to 0.920.

![Constellation maps for each label](results/figures/constellation/maps.png)

**Tracking the strongest peak every 1 ms works alone (0.834) but barely helps MFCCs (0.863 → 0.867).**

![Peak tracking vs MFCC classifiers](results/figures/peak_tracking/classifiers.png)

**Speech is spread evenly through the clips.** At any minute, about half the movies have speech, in a steady mix of conditions.

![Share of movies with speech at each minute of the clip](results/figures/dataset/timeline.png)

## Protocol

- **Frames:** 10 ms. Every model's output is resampled onto this grid.
- **Target:** `NO_SPEECH` → 0; the three speech labels → 1. Unlabelled frames are ignored.
- **Overall:** ROC-AUC (threshold-free), F1/precision/recall/FPR at 0.5, and best F1 over all thresholds (oracle, reference only).
- **Boundaries:** at the loosest threshold with ≤5% frame FPR: start delay (median, p90), share of each speech
  segment's first 200 ms missed, missed segments, hangover, false triggers per minute of non-speech.
- **Per condition:** each speech type against all `NO_SPEECH` frames: ROC-AUC, recall@0.5, TPR at FPR = 0.315 (the AVA-Speech paper's operating point).
- **Streaming:** every model is causal. Latency = frame or chunk length + look-ahead.
- `results.json` also holds per-clip ROC-AUC for spotting hard movies.

## Models

| name | what it is |
|---|---|
| `energy` | frame log energy relative to a running noise floor (past 3 s) |
| `webrtc_1`, `webrtc_3` | WebRTC VAD at aggressiveness 1 / 3; binary output averaged over the past 90 ms |
| `silero` | Silero VAD v5, 32 ms chunks, stateful |
| `mfcc_stream` | gradient boosting on streaming MFCCs with running-mean context, 32 ms chunks |
| `gru` | 2 causal convs + GRU over 40 log-mel bands, 32 ms chunks, ~45k parameters |
| `*+hmm` | any of the above through a causal two-state HMM filter (no added latency) |

Trained models for live use are in `results/models/`. `vadbench.stream.StreamingMFCC` and `vadbench.gru.GRUStream`
run them one 512-sample chunk at a time; tests check they match the whole-clip versions.

## Layout

```
vadbench/
  data.py         labels, audio discovery, Dataset helper
  metrics.py      frame and boundary metrics
  models.py       model registry (energy, WebRTC, Silero, cached cross-validated models)
  stream.py       streaming MFCC features
  gru.py          causal CRNN and its streaming wrapper
  features.py     causal MFCC and 1 ms peak-tracking features
  smoothing.py    HMM forward filter
  benchmark.py    `vadbench run`
  sweep.py        `vadbench sweep`
  train/          `vadbench train mfcc_stream|gru`
  analysis/       `vadbench analyze <study>`
tests/
results/          committed reports, figures and trained models (cache excluded)
docs/findings.md
```

## Adding your model

In `vadbench/models.py`, write `fn(audio: np.ndarray, n_frames: int) -> np.ndarray`.
`audio` is 16 kHz float32 mono; return `n_frames` speech probabilities at a 10 ms hop
(`_to_grid(probs, your_hop_seconds, n_frames)` does the resampling). Add it to `MODELS` and `LATENCY_MS`,
then `vadbench run --models yourmodel`.

## License

MIT for the code. AVA-Speech labels and audio are Google's and come under their own terms.
