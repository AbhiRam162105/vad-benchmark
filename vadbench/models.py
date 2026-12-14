"""VAD models. Each takes 16 kHz float32 audio and returns P(speech) per 10 ms frame.

Every model must be streamable: the output for frame t may use audio up to t + its declared
lookahead only. LATENCY_MS records frame/chunk length + lookahead, reported alongside accuracy.

To add your own model, write a function with the same signature, register it in MODELS and LATENCY_MS.
"""
import numpy as np

from .data import HOP, SR


def _to_grid(probs: np.ndarray, model_hop: float, n_frames: int) -> np.ndarray:
    """Resample a model's frame-rate output onto the 10 ms evaluation grid (sample-and-hold)."""
    idx = np.minimum((np.arange(n_frames) * HOP / model_hop).astype(int), len(probs) - 1)
    return probs[idx].astype(np.float32)


def _causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over the current and previous n-1 values (shorter at the start)."""
    c = np.cumsum(np.concatenate([[0.0], x]))
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - n, 0)]) / np.minimum(i, n)


def energy(audio: np.ndarray, n_frames: int) -> np.ndarray:
    """Naive baseline: frame log-energy relative to a running noise floor (past 3 s only)."""
    import pandas as pd

    w = int(SR * HOP)
    frames = audio[: len(audio) // w * w].reshape(-1, w)
    e = pd.Series(10 * np.log10((frames ** 2).mean(1) + 1e-10))
    floor = e.rolling(300, min_periods=1).quantile(0.1)
    p = np.clip((e - floor) / 30, 0, 1).values
    return _to_grid(p, HOP, n_frames)


def _webrtc(mode: int):
    def run(audio: np.ndarray, n_frames: int) -> np.ndarray:
        import webrtcvad

        vad = webrtcvad.Vad(mode)
        w = int(SR * 0.03)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        n = len(pcm) // w
        # WebRTC is binary; average the last 3 decisions (90 ms, past only) so the score is rankable.
        dec = np.array([vad.is_speech(pcm[i * w:(i + 1) * w].tobytes(), SR) for i in range(n)], float)
        return _to_grid(_causal_mean(dec, 3), 0.03, n_frames)
    return run


def silero(audio: np.ndarray, n_frames: int) -> np.ndarray:
    import torch
    from silero_vad import load_silero_vad

    global _silero_model
    if "_silero_model" not in globals():
        _silero_model = load_silero_vad()
    model = _silero_model
    model.reset_states()
    w = 512  # 32 ms at 16 kHz, streamed chunk by chunk (stateful, causal)
    x = torch.from_numpy(audio[: len(audio) // w * w]).float()
    probs = []
    with torch.no_grad():
        for chunk in x.split(w):
            probs.append(model(chunk.unsqueeze(0), SR).item())
    return _to_grid(np.array(probs), w / SR, n_frames)


def cross_validated(audio: np.ndarray, n_frames: int) -> np.ndarray:
    """Placeholder for models trained on AVA itself (mfcc_stream, gru). Their benchmark scores must come
    from cross-validation, so their train_*.py script writes held-out predictions straight to the cache."""
    raise RuntimeError("cross-validated model: run its train_*.py script first")


MODELS = {
    "energy": energy,
    "webrtc_1": _webrtc(1),
    "webrtc_3": _webrtc(3),
    "silero": silero,
    "mfcc_stream": cross_validated,   # train_mfcc_stream.py
    "gru": cross_validated,           # train_gru.py
}

# Derived models: a base model's cached output passed through causal HMM smoothing
# (vadbench/smoothing.py). name -> (base model, base chunk seconds, switch probability per chunk).
# 0.008 per 32 ms chunk ≈ the ~15 speech/non-speech boundaries per minute seen in AVA-Speech.
DERIVED = {
    "silero+hmm": ("silero", 0.032, 0.008),
    "mfcc_stream+hmm": ("mfcc_stream", 0.032, 0.008),
    "gru+hmm": ("gru", 0.032, 0.008),
}

# Algorithmic latency: frame or chunk length + lookahead (all models here use no lookahead;
# HMM smoothing is causal and adds none).
LATENCY_MS = {"energy": 10, "webrtc_1": 30, "webrtc_3": 30, "silero": 32, "mfcc_stream": 32,
              "silero+hmm": 32, "mfcc_stream+hmm": 32, "gru": 32, "gru+hmm": 32}
