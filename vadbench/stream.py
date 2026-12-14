"""Streaming MFCC + context VAD, chunked like Silero.

Each call takes 512 new samples (32 ms at 16 kHz). The previous chunk's last 64 samples are prepended,
so features are computed on 576 samples (36 ms). Context lives in a small carried state rather than a
re-read buffer:

- previous feature vector (for deltas)
- slow running mean, 3 s  (cepstral mean normalisation + energy relative to the background)
- running mean and variance of the normalised features at 100 ms and 500 ms

`chunk_features` computes the same thing for a whole clip at once (for training);
`StreamingMFCC` computes it one chunk at a time (for live use). They are tested to agree.
"""
import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

from .data import SR

CHUNK = 512
CONTEXT = 64
WIN = CHUNK + CONTEXT          # 576 samples
N_FFT = 1024                   # zero-padded
CHUNK_S = CHUNK / SR           # 0.032
TAU_SLOW, TAUS = 3.0, (0.1, 0.5)

_FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
_WINDOW = np.hanning(WIN)


def _mel_fb(n_mels=40):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel2hz(np.linspace(0, hz2mel(SR / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(_FREQS)))
    for m in range(n_mels):
        lo, mid, hi = edges[m:m + 3]
        fb[m] = np.clip(np.minimum((_FREQS - lo) / (mid - lo), (hi - _FREQS) / (hi - mid)), 0, None)
    return fb


_MEL = _mel_fb()
_alpha = lambda tau: 1 - np.exp(-CHUNK_S / tau)

BASE = [f"mfcc{i}" for i in range(13)] + ["logE"]
COLS = (BASE + [c + " norm" for c in BASE] + [c + " Δ" for c in BASE]
        + [f"{c} mean{int(t * 1000)}" for t in TAUS for c in BASE]
        + [f"{c} var{int(t * 1000)}" for t in TAUS for c in BASE])


def _base(frames: np.ndarray) -> np.ndarray:
    """(n, 576) windows → (n, 14): 13 MFCCs + log energy."""
    P = np.abs(np.fft.rfft(frames * _WINDOW, n=N_FFT, axis=1)) ** 2
    mf = dct(np.log(P @ _MEL.T + 1e-10), type=2, axis=1, norm="ortho")[:, :13]
    return np.column_stack([mf, np.log(P.sum(1) + 1e-10)])


def _ema(x, alpha):
    """y[0] = x[0]; y[n] = (1 - alpha) y[n-1] + alpha x[n], along axis 0."""
    zi = ((1 - alpha) * x[0])[None, :]
    return lfilter([alpha], [1, -(1 - alpha)], x, axis=0, zi=zi)[0]


def _ema_var(x, mean, alpha):
    """v[-1] = 0; v[n] = (1 - alpha) v[n-1] + alpha (x[n] - mean[n])^2."""
    return lfilter([alpha], [1, -(1 - alpha)], (x - mean) ** 2, axis=0)


def chunk_features(audio: np.ndarray) -> np.ndarray:
    """(n_chunks, 98) features for a whole clip, identical to feeding StreamingMFCC chunk by chunk."""
    n = len(audio) // CHUNK
    padded = np.concatenate([np.zeros(CONTEXT, audio.dtype), audio[: n * CHUNK]])
    idx = CHUNK * np.arange(n)[:, None] + np.arange(WIN)[None, :]
    base = _base(padded[idx].astype(np.float64))
    norm = base - _ema(base, _alpha(TAU_SLOW))
    delta = base - np.vstack([base[:1], base[:-1]])
    means = [_ema(norm, _alpha(t)) for t in TAUS]
    vars_ = [_ema_var(norm, m, _alpha(t)) for m, t in zip(means, TAUS)]
    return np.hstack([base, norm, delta, *means, *vars_]).astype(np.float32)


class StreamingMFCC:
    """Feed 512-sample chunks; get one feature vector (and, with a model, P(speech)) per chunk."""

    def __init__(self, model=None):
        self.model = model
        self.reset()

    def reset(self):
        self.tail = np.zeros(CONTEXT)
        self.prev = self.slow = None
        self.means = [None] * len(TAUS)
        self.vars = [np.zeros(len(BASE)) for _ in TAUS]

    def features(self, chunk: np.ndarray) -> np.ndarray:
        assert len(chunk) == CHUNK, f"expected {CHUNK} samples, got {len(chunk)}"
        buf = np.concatenate([self.tail, chunk.astype(np.float64)])
        self.tail = buf[-CONTEXT:]
        b = _base(buf[None, :])[0]
        a = _alpha(TAU_SLOW)
        self.slow = b if self.slow is None else (1 - a) * self.slow + a * b
        norm = b - self.slow
        delta = b - (b if self.prev is None else self.prev)
        self.prev = b
        for i, t in enumerate(TAUS):
            a = _alpha(t)
            self.means[i] = norm if self.means[i] is None else (1 - a) * self.means[i] + a * norm
            self.vars[i] = (1 - a) * self.vars[i] + a * (norm - self.means[i]) ** 2
        return np.concatenate([b, norm, delta, *self.means, *self.vars]).astype(np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        return float(self.model.predict_proba(self.features(chunk)[None, :])[0, 1])
