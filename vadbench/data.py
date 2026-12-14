"""AVA-Speech download and frame-level label construction."""
import csv
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

LABELS_URL = "https://research.google.com/ava/download/ava_speech_labels_v1.csv"
NAMES_URL = "https://s3.amazonaws.com/ava-dataset/annotations/ava_speech_file_names_v1.txt"
VIDEO_URL = "https://s3.amazonaws.com/ava-dataset/trainval/{}"

SR = 16000
CLIP_START = 900.0   # every AVA-Speech clip covers 900s-1800s of its movie
CLIP_DUR = 900.0
HOP = 0.01           # evaluation frame size: 10 ms

CONDITIONS = ["NO_SPEECH", "CLEAN_SPEECH", "SPEECH_WITH_MUSIC", "SPEECH_WITH_NOISE"]
IGNORE = -1


def fetch_annotations(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for url, name in [(LABELS_URL, "labels.csv"), (NAMES_URL, "file_names.txt")]:
        dst = root / name
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
    return root / "labels.csv", root / "file_names.txt"


def _extract_audio(filename: str, dst: Path) -> str:
    if dst.exists():
        return f"skip {dst.name}"
    tmp = dst.with_suffix(".part.wav")
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-ss", str(CLIP_START), "-t", str(CLIP_DUR),
        "-i", VIDEO_URL.format(filename),
        "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(tmp),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"FAIL {filename}: {r.stderr.strip()[:200]}"
    tmp.rename(dst)
    return f"ok   {dst.name}"


def download(root: Path, limit: int | None = None, workers: int = 8):
    """Pull only the 15-minute audio slice of each movie, as 16 kHz mono wav."""
    _, names_path = fetch_annotations(root)
    names = names_path.read_text().split()
    if limit:
        names = names[:limit]
    audio_dir = root / "audio"
    audio_dir.mkdir(exist_ok=True)
    jobs = [(n, audio_dir / f"{Path(n).stem}.wav") for n in names]
    with ThreadPoolExecutor(workers) as ex:
        for i, msg in enumerate(ex.map(lambda j: _extract_audio(*j), jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)


MIRROR_DIR = "human-ava-speech"   # Hugging Face mirror: nccratliri/vad-human-ava-speech
MIRROR_REPO = "nccratliri/vad-human-ava-speech"


def fetch_mirror(root: Path):
    """Download all 160 clips as 16 kHz wavs (4.6 GB) plus the official labels. Resumes if interrupted."""
    from huggingface_hub import snapshot_download

    fetch_annotations(root)
    snapshot_download(MIRROR_REPO, local_dir=root / MIRROR_DIR, repo_type="dataset")


def find_audio(root: Path) -> dict[str, Path]:
    """Map video id -> 16 kHz wav. The HF mirror wins; clips we extracted ourselves fill any gaps."""
    found = {p.stem: p for p in (root / "audio").glob("*.wav") if not p.name.endswith(".part.wav")}
    for p in (root / MIRROR_DIR).glob("*/human_*_clip.wav"):
        found[p.stem[len("human_"):-len("_clip")]] = p
    return dict(sorted(found.items()))


def load_segments(labels_path: Path) -> dict[str, list[tuple[float, float, str]]]:
    segs: dict[str, list] = {}
    with open(labels_path) as f:
        for vid, s, e, lab in csv.reader(f):
            segs.setdefault(vid, []).append((float(s), float(e), lab))
    return segs


def frame_labels(segments, n_frames: int):
    """Per-10ms-frame arrays: condition index (IGNORE where unlabeled) and binary target."""
    cond = np.full(n_frames, IGNORE, dtype=np.int8)
    for s, e, lab in segments:
        a = int(round((s - CLIP_START) / HOP))
        b = int(round((e - CLIP_START) / HOP))
        cond[max(a, 0):min(b, n_frames)] = CONDITIONS.index(lab)
    target = np.where(cond == IGNORE, IGNORE, (cond > 0).astype(np.int8))
    return cond, target


N_FRAMES = int(round(CLIP_DUR / HOP))


class Dataset:
    """Labels and audio paths for every clip that has both."""

    def __init__(self, root: Path):
        self.root = root
        self.labels_path = root / "labels.csv"
        if not self.labels_path.exists():
            fetch_annotations(root)
        self.segments = load_segments(self.labels_path)
        self.audio = find_audio(root)
        self.videos = [v for v in self.audio if v in self.segments]
        if not self.videos:
            raise SystemExit(f"No audio found under {root}. See README: Get the audio.")

    def read(self, video: str) -> np.ndarray:
        import soundfile as sf
        return sf.read(self.audio[video], dtype="float32")[0]

    def duration(self, video: str) -> float:
        import soundfile as sf
        return sf.info(self.audio[video]).duration

    def labels(self, video: str, n_frames: int = N_FRAMES, trim_to_audio: bool = False):
        """(cond, target) per 10 ms frame. trim_to_audio ignores frames past the end of a short mirror clip."""
        cond, target = frame_labels(self.segments[video], n_frames)
        if trim_to_audio:
            k = int(self.duration(video) / HOP)
            cond[k:] = target[k:] = IGNORE
        return cond, target

    def sample(self, every: int = 8) -> list[str]:
        """Every n-th full-length clip: a spread across the dataset used by the feature studies (20 movies)."""
        return [v for v in self.videos if self.duration(v) >= CLIP_DUR - 1][::every]
