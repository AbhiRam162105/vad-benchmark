import numpy as np

from vadbench.models import _to_grid
from vadbench.smoothing import hmm_filter, native_chunks


def test_switch_half_is_identity():
    """With a 50% switch probability the prior is always 0.5, so the filter returns its input."""
    p = np.random.default_rng(0).uniform(0.01, 0.99, 500)
    np.testing.assert_allclose(hmm_filter(p, 0.5), p, rtol=1e-9)


def test_smoothing_suppresses_a_single_blip():
    p = np.full(100, 0.05); p[50] = 0.9
    assert hmm_filter(p, 0.008)[50] < 0.5


def test_native_chunks_roundtrip():
    chunks = np.random.default_rng(1).uniform(size=200).astype(np.float32)
    grid = _to_grid(chunks, 0.032, int(200 * 3.2))
    np.testing.assert_array_equal(native_chunks(grid, 0.032), chunks)
