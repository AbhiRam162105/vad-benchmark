"""Live (chunk-by-chunk) feature and model paths must match the whole-clip versions used for training."""
import numpy as np
import torch

from vadbench.gru import CausalCRNN, GRUStream, gru_inputs
from vadbench.stream import CHUNK, StreamingMFCC, chunk_features


def _audio(seconds=3, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, 16000 * seconds).astype(np.float32)


def test_streaming_mfcc_matches_whole_clip():
    a = _audio()
    whole = chunk_features(a)
    s = StreamingMFCC()
    live = np.stack([s.features(a[i * CHUNK:(i + 1) * CHUNK]) for i in range(len(a) // CHUNK)])
    np.testing.assert_allclose(live, whole, rtol=1e-4, atol=1e-4)


def test_gru_stream_matches_full_sequence():
    torch.manual_seed(0)
    model = CausalCRNN().eval()
    a = _audio(seed=1)
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(gru_inputs(a))[None])
    full = torch.sigmoid(logits)[0].numpy()
    s = GRUStream(model)
    live = np.array([s(a[i * CHUNK:(i + 1) * CHUNK]) for i in range(len(a) // CHUNK)])
    np.testing.assert_allclose(live, full, rtol=1e-4, atol=1e-5)
