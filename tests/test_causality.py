"""Features for 10 ms frame t may use audio only up to the end of frame t."""
import numpy as np
import pytest

from vadbench.analysis.lookahead import frame_features
from vadbench.data import N_FRAMES
from vadbench.features import mfcc_features, track_features

T = 150   # check frame 150 (1.5 s)


def _pair():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, N_FRAMES * 160).astype(np.float32)
    b = a.copy()
    b[160 * (T + 1):] = rng.normal(0, 0.5, len(b) - 160 * (T + 1))   # change only the future
    return a, b


@pytest.mark.parametrize("fn", [lambda x: mfcc_features(x, N_FRAMES), frame_features,
                                lambda x: track_features(x, N_FRAMES)])
def test_future_audio_does_not_leak(fn):
    a, b = _pair()
    np.testing.assert_array_equal(fn(a)[: T + 1], fn(b)[: T + 1])
