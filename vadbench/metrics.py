"""Frame-level scoring: ROC-AUC, F1, and per-condition breakdown."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from .data import CONDITIONS

# The AVA-Speech paper reports TPR at this fixed false-positive rate.
PAPER_FPR = 0.315


def _tpr_at_fpr(y, p, fpr_target):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


# Boundary metrics are measured at the threshold giving this frame false-positive rate, so models
# are compared at the same false-alarm budget rather than at their arbitrary 0.5 points.
EVENT_FPR = 0.05
ONSET_WINDOW = 20  # frames (200 ms): "the start of the word"


def operating_point(probs, target, fpr=EVENT_FPR) -> np.ndarray:
    """Binary decisions at the loosest threshold whose frame FPR stays within budget.

    Models with coarse scores (e.g. WebRTC's few discrete values) may not reach the budget at any
    threshold that still fires; they then run at their strictest firing threshold, and the caller
    reports the FPR actually used.
    """
    neg = np.sort(probs[target == 0])
    levels = np.unique(probs[target >= 0])
    fpr_at = 1 - np.searchsorted(neg, levels, side="left") / len(neg)   # FPR of "probs >= level"
    ok = levels[fpr_at <= fpr]
    return probs >= (ok.min() if len(ok) else levels.max())


def _runs(mask: np.ndarray):
    """(start, end) index pairs of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def boundary_metrics(pred: np.ndarray, target: np.ndarray, hop_ms: float = 10.0) -> dict:
    """Event-level behaviour of a binary frame decision against the reference.

    pred and target are aligned frame arrays (target: 1 speech, 0 non-speech, -1 ignore).
    """
    pred = pred.astype(bool)
    starts, ends = _runs(target == 1)
    latencies, clipped, missed, hangovers = [], [], 0, []
    for s, e in zip(starts, ends):
        hit = np.flatnonzero(pred[s:e])
        if len(hit):
            latencies.append(hit[0] * hop_ms)
        else:
            missed += 1
        w = min(ONSET_WINDOW, e - s)
        clipped.append(1 - pred[s:s + w].mean())
        if e < len(target) and target[e] == 0 and pred[e - 1]:
            off = np.flatnonzero(~pred[e:])
            hangovers.append((off[0] if len(off) else len(pred) - e) * hop_ms)
    p_starts, p_ends = _runs(pred & (target >= 0))
    false_triggers = sum(1 for s, e in zip(p_starts, p_ends) if not (target[s:e] == 1).any())
    nonspeech_min = (target == 0).sum() * hop_ms / 60000
    return {
        "onset_latency_ms_median": float(np.median(latencies)) if latencies else float("nan"),
        "onset_latency_ms_p90": float(np.percentile(latencies, 90)) if latencies else float("nan"),
        "onset_clipped_frac": float(np.mean(clipped)) if clipped else float("nan"),
        "missed_segments_frac": missed / max(len(starts), 1),
        "hangover_ms_median": float(np.median(hangovers)) if hangovers else 0.0,
        "false_triggers_per_min": false_triggers / max(nonspeech_min, 1e-9),
    }


def score(probs: np.ndarray, target: np.ndarray, cond: np.ndarray, threshold: float = 0.5) -> dict:
    keep = target >= 0
    y, p, c = target[keep], probs[keep], cond[keep]

    pred = p >= threshold
    out = {
        "frames": int(len(y)),
        "speech_frac": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1@0.5": float(f1_score(y, pred)),
        "precision@0.5": float((pred & (y == 1)).sum() / max(pred.sum(), 1)),
        "recall@0.5": float((pred & (y == 1)).sum() / max((y == 1).sum(), 1)),
        "fpr@0.5": float((pred & (y == 0)).sum() / max((y == 0).sum(), 1)),
    }

    # Best achievable F1 over all thresholds (oracle threshold, reported for reference only).
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    f1s = 2 * tp / (k + y.sum())
    i = int(f1s.argmax())
    out["best_f1"] = float(f1s[i])
    out["best_f1_threshold"] = float(p[order][i])
    out["tpr@fpr0.315"] = _tpr_at_fpr(y, p, PAPER_FPR)

    # Boundary behaviour at a fixed false-alarm budget, on the unfiltered frame sequence
    # (segment structure needs the original ordering, including ignored frames).
    pred_ev = operating_point(probs, target)
    out["event_fpr"] = float(pred_ev[target == 0].mean())
    out |= boundary_metrics(pred_ev, target)

    # Per condition: each speech type vs. all NO_SPEECH frames.
    neg = c == 0
    for ci, name in enumerate(CONDITIONS[1:], 1):
        pos = c == ci
        if not pos.any() or not neg.any():
            continue
        sel = pos | neg
        out[f"{name}/roc_auc"] = float(roc_auc_score(pos[sel], p[sel]))
        out[f"{name}/recall@0.5"] = float(pred[pos].mean())
        out[f"{name}/tpr@fpr0.315"] = _tpr_at_fpr(pos[sel], p[sel], PAPER_FPR)
    return out
