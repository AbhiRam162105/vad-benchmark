"""The committed models in results/models/ load with the pinned dependencies and run live."""
from pathlib import Path

import joblib
import numpy as np
import torch

from vadbench.gru import CausalCRNN, GRUStream
from vadbench.stream import CHUNK, StreamingMFCC

MODELS = Path(__file__).resolve().parents[1] / "results" / "models"


def _chunks(n=20):
    a = np.random.default_rng(0).normal(0, 0.1, CHUNK * n).astype(np.float32)
    return [a[i * CHUNK:(i + 1) * CHUNK] for i in range(n)]


def test_gru_checkpoint_runs():
    model = CausalCRNN()
    model.load_state_dict(torch.load(MODELS / "gru.pt"))
    stream = GRUStream(model)
    p = [stream(c) for c in _chunks()]
    assert all(0 <= x <= 1 for x in p)


def test_mfcc_stream_model_runs():
    stream = StreamingMFCC(joblib.load(MODELS / "mfcc_stream.joblib"))
    p = [stream(c) for c in _chunks()]
    assert all(0 <= x <= 1 for x in p)
