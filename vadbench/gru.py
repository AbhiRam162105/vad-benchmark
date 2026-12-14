"""Causal CRNN VAD (2 causal convs + GRU), chunked like Silero: 512 new samples + 64 context per call.

Inputs per 32 ms chunk (42): 40 log-mel bands + log energy, each minus its 3 s running mean (causal
mic/room normalisation), plus raw log energy. `gru_inputs` computes them for a whole clip;
`GRUStream` steps one chunk at a time with carried state, and is tested to match full-sequence inference.
"""
import numpy as np
import torch
from torch import nn

from .stream import CHUNK, CONTEXT, N_FFT, TAU_SLOW, WIN, _MEL, _WINDOW, _alpha, _ema

N_IN, HIDDEN, KERNEL = 42, 64, 3


def _logmel(frames: np.ndarray) -> np.ndarray:
    P = np.abs(np.fft.rfft(frames * _WINDOW, n=N_FFT, axis=1)) ** 2
    return np.column_stack([np.log(P @ _MEL.T + 1e-10), np.log(P.sum(1) + 1e-10)])


def gru_inputs(audio: np.ndarray) -> np.ndarray:
    """(n_chunks, 42) inputs for a whole clip."""
    n = len(audio) // CHUNK
    padded = np.concatenate([np.zeros(CONTEXT, audio.dtype), audio[: n * CHUNK]])
    idx = CHUNK * np.arange(n)[:, None] + np.arange(WIN)[None, :]
    lm = _logmel(padded[idx].astype(np.float64))
    return np.column_stack([lm - _ema(lm, _alpha(TAU_SLOW)), lm[:, -1]]).astype(np.float32)


class CausalCRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(N_IN))
        self.register_buffer("sd", torch.ones(N_IN))
        self.conv1 = nn.Conv1d(N_IN, HIDDEN, KERNEL)
        self.conv2 = nn.Conv1d(HIDDEN, HIDDEN, KERNEL)
        self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x, h=None):
        """x: (B, T, 42) → logits (B, T). Left-padding makes both convs causal."""
        x = ((x - self.mu) / self.sd).transpose(1, 2)
        x = torch.relu(self.conv1(nn.functional.pad(x, (KERNEL - 1, 0))))
        x = torch.relu(self.conv2(nn.functional.pad(x, (KERNEL - 1, 0))))
        y, h = self.gru(x.transpose(1, 2), h)
        return self.head(y).squeeze(-1), h


class GRUStream:
    """Feed 512-sample chunks; get P(speech) per chunk. State: audio tail, 3 s mean, conv buffers, GRU h."""

    def __init__(self, model: CausalCRNN):
        self.m = model.eval()
        self.reset()

    def reset(self):
        self.tail = np.zeros(CONTEXT)
        self.slow = None
        self.buf1 = torch.zeros(1, N_IN, KERNEL - 1)       # zeros = the forward pass's left padding
        self.buf2 = torch.zeros(1, HIDDEN, KERNEL - 1)
        self.h = None

    @torch.no_grad()
    def __call__(self, chunk: np.ndarray) -> float:
        assert len(chunk) == CHUNK
        buf = np.concatenate([self.tail, chunk.astype(np.float64)])
        self.tail = buf[-CONTEXT:]
        lm = _logmel(buf[None, :])[0]
        a = _alpha(TAU_SLOW)
        self.slow = lm if self.slow is None else (1 - a) * self.slow + a * lm
        x = torch.from_numpy(np.concatenate([lm - self.slow, lm[-1:]]).astype(np.float32))
        x = ((x - self.m.mu) / self.m.sd)[None, :, None]                       # (1, 42, 1)
        w1 = torch.cat([self.buf1, x], 2); self.buf1 = w1[:, :, 1:]
        z = torch.relu(self.m.conv1(w1))                                       # (1, 64, 1)
        w2 = torch.cat([self.buf2, z], 2); self.buf2 = w2[:, :, 1:]
        z = torch.relu(self.m.conv2(w2)).transpose(1, 2)                       # (1, 1, 64)
        y, self.h = self.m.gru(z, self.h)
        return float(torch.sigmoid(self.m.head(y))[0, 0, 0])
