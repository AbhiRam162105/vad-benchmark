"""Causal post-processing: a two-state HMM forward filter over a VAD's per-chunk probabilities.

States: non-speech / speech, with a symmetric per-step switch probability. The classifier's output p
is treated as a posterior with a 50% prior, so its likelihood ratio is p / (1 - p). The filter only
uses the past (zero added latency) and returns a smoothed P(speech) per step, so the benchmark's
AUC and boundary metrics apply unchanged.
"""
import numpy as np

EPS = 1e-4


def hmm_filter(p: np.ndarray, switch: float) -> np.ndarray:
    """Online forward filter. p: (steps,) or (steps, streams) probabilities; streams run in parallel."""
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    lr = p / (1 - p)
    out = np.empty_like(p)
    post = np.full(p.shape[1:], 0.5)
    for t in range(len(p)):
        prior = post * (1 - switch) + (1 - post) * switch          # predict
        num = prior * lr[t]
        post = num / (num + (1 - prior))                            # update
        out[t] = post
    return out


def native_chunks(grid_probs: np.ndarray, chunk_s: float, hop_s: float = 0.01) -> np.ndarray:
    """Recover a chunk-rate model's own outputs from its sample-and-hold 10 ms grid."""
    n = int(len(grid_probs) * hop_s / chunk_s)
    return grid_probs[np.ceil(np.arange(n) * chunk_s / hop_s).astype(int)]
