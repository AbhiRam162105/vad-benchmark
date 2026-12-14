"""Causal frame features for 10 ms VAD decisions.

Row t of every feature matrix uses audio only up to the end of 10 ms frame t (samples < 160 * (t + 1)).
"""
import numpy as np
import pandas as pd
from scipy.fft import dct

from .data import HOP, SR

N_FFT = 512                                  # 32 ms window
FRAME = int(SR * HOP)                        # 160 samples = 10 ms
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
WINDOW = np.hanning(N_FFT).astype(np.float32)


def _mel_filterbank(n_mels=40):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel2hz(np.linspace(0, hz2mel(SR / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(FREQS)))
    for m in range(n_mels):
        lo, mid, hi = edges[m:m + 3]
        fb[m] = np.clip(np.minimum((FREQS - lo) / (mid - lo), (hi - FREQS) / (hi - mid)), 0, None)
    return fb


MEL_FB = _mel_filterbank()


def _causal_roll(x, n, fn):
    return getattr(pd.DataFrame(x).rolling(n, min_periods=1), fn)().values


def _fit_frames(X, n_frames, align):
    """Shift so row t only sees audio up to the end of frame t, then pad/trim to n_frames."""
    X = np.vstack([np.repeat(X[:1], align, 0), X])[:n_frames]
    if len(X) < n_frames:
        X = np.vstack([X, np.repeat(X[-1:], n_frames - len(X), 0)])
    return X.astype(np.float32)


# --- MFCC family (same as eda.ipynb section 9, minus the constellation columns) -------------------

MFCC_COLS = [f"mfcc{i}" for i in range(13)] + ["logE"]
MFCC_COLS = MFCC_COLS + [c + " Δ" for c in MFCC_COLS] + [c + " mean300" for c in MFCC_COLS] \
            + [c + " std300" for c in MFCC_COLS]


def mfcc_features(a: np.ndarray, n_frames: int) -> np.ndarray:
    """(n_frames, 56): 13 MFCCs + log energy, 20 ms deltas, past-300 ms mean and std."""
    n = (len(a) - N_FFT) // FRAME
    idx = np.arange(N_FFT)[None, :] + FRAME * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(a[idx] * WINDOW, axis=1)) ** 2
    base = np.column_stack([dct(np.log(P @ MEL_FB.T + 1e-10), type=2, axis=1, norm="ortho")[:, :13],
                            np.log(P.sum(1) + 1e-10)])
    delta = base - np.vstack([np.repeat(base[:1], 2, 0), base[:-2]])
    mean, std = _causal_roll(base, 30, "mean"), np.nan_to_num(_causal_roll(base, 30, "std"))
    # STFT frame k's window ends at sample 160k + 512, inside 10 ms frame k + 3.
    return _fit_frames(np.hstack([base, delta, mean, std]), n_frames, align=3)


# --- Peak tracking at 1 ms -----------------------------------------------------------------------

TRACK_HOP = 16          # 1 ms
TRACK_N = 30            # 30 estimates = the last 30 ms
TRACK_BAND = (FREQS >= 80) & (FREQS <= 4000)
JUMP_HZ = 50            # a frame-to-frame move bigger than this counts as a jump, not a glide


def peak_frequency(frames_windowed: np.ndarray):
    """Sub-bin frequency and level (dB) of the strongest in-band peak per frame.

    Parabolic interpolation on log magnitude around the max bin (standard sub-bin estimator).
    """
    mag = 20 * np.log10(np.abs(np.fft.rfft(frames_windowed, axis=1)) + 1e-10)
    band = np.flatnonzero(TRACK_BAND)
    k = band[0] + mag[:, band].argmax(1)
    r = np.arange(len(k))
    a, b, c = mag[r, k - 1], mag[r, k], mag[r, k + 1]
    den = a - 2 * b + c
    delta = np.where(den != 0, 0.5 * (a - c) / np.where(den == 0, 1, den), 0.0)
    return (k + delta) * SR / N_FFT, b - 0.25 * (a - c) * delta


def track_peaks(a: np.ndarray, chunk_s: float = 60.0):
    """Peak frequency (Hz) and level (dB) every 1 ms, from 32 ms windows. Processed in chunks."""
    n = (len(a) - N_FFT) // TRACK_HOP
    per = int(chunk_s * 1000)
    hz, db = np.empty(n), np.empty(n)
    for s in range(0, n, per):
        j = np.arange(s, min(s + per, n))
        idx = TRACK_HOP * j[:, None] + np.arange(N_FFT)[None, :]
        hz[j], db[j] = peak_frequency(a[idx] * WINDOW)
    return hz, db


TRACK_COLS = ["pk_hz", "pk_db", "pk_slope_hz_per_ms", "pk_jitter_hz", "pk_jitter_rel", "pk_range_hz",
              "pk_jumps", "pk_db_change"]
TRACK_COLS = TRACK_COLS + [c + " mean300" for c in TRACK_COLS] + [c + " std300" for c in TRACK_COLS]


def track_features(a: np.ndarray, n_frames: int) -> np.ndarray:
    """(n_frames, 24) features of the peak trajectory over the last 30 ms (30 × 1 ms) + past-300 ms stats."""
    hz, db = track_peaks(a)
    # 1 ms frame j's window ends at sample 16j + 512; for 10 ms frame t (ends at 160(t+1)) the last
    # usable j is 10t - 22. Take the 30 estimates ending there.
    last = 10 * np.arange(n_frames) - 22
    J = np.clip(last[:, None] - np.arange(TRACK_N)[::-1][None, :], 0, len(hz) - 1)
    F, D = hz[J], db[J]                                             # (n_frames, 30)
    x = np.arange(TRACK_N) - (TRACK_N - 1) / 2
    fm = F.mean(1)
    slope = ((F - fm[:, None]) * x).sum(1) / (x ** 2).sum()         # Hz per 1 ms step
    resid = F - fm[:, None] - slope[:, None] * x
    jitter = resid.std(1)
    feats = np.column_stack([
        fm, D.mean(1), slope, jitter, jitter / np.maximum(fm, 1),
        F.max(1) - F.min(1), (np.abs(np.diff(F, axis=1)) > JUMP_HZ).sum(1), D[:, -1] - D[:, 0],
    ])
    mean, std = _causal_roll(feats, 30, "mean"), np.nan_to_num(_causal_roll(feats, 30, "std"))
    return np.hstack([feats, mean, std]).astype(np.float32)
