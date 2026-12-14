import numpy as np

from vadbench.metrics import boundary_metrics, score


def test_perfect_detector_scores_one():
    target = np.array([0] * 50 + [1] * 50 + [0] * 50, np.int8)
    cond = np.where(target == 1, 1, 0).astype(np.int8)
    r = score(target.astype(float), target, cond)
    assert r["roc_auc"] == 1.0 and r["f1@0.5"] == 1.0
    assert r["onset_latency_ms_median"] == 0 and r["onset_clipped_frac"] == 0
    assert r["false_triggers_per_min"] == 0


def test_late_onset_is_measured_in_ms_and_clipping():
    target = np.array([0] * 30 + [1] * 60 + [0] * 30, np.int8)
    pred = np.zeros_like(target, bool)
    pred[30 + 15:90] = True                       # fires 150 ms late
    r = boundary_metrics(pred, target)
    assert r["onset_latency_ms_median"] == 150
    assert np.isclose(r["onset_clipped_frac"], 15 / 20)   # 15 of the first 20 frames missed


def test_ignored_frames_do_not_count():
    target = np.array([-1] * 20 + [0] * 40 + [1] * 40, np.int8)
    cond = np.where(target == 1, 1, np.where(target == 0, 0, -1)).astype(np.int8)
    probs = np.r_[np.ones(20), np.zeros(40), np.ones(40)]   # "wrong" only on ignored frames
    assert score(probs, target, cond)["roc_auc"] == 1.0
