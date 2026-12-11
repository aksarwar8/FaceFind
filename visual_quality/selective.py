"""Tie-aware risk and coverage for emitted detections."""
import numpy as np


def ranking(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    if (scores.ndim != 1 or labels.shape != scores.shape or not len(scores)
            or not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Expected finite scores and aligned binary labels")
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]) + 1, len(order)]
    positives = np.cumsum(labels[order])[ends-1]
    return ends, positives, ordered[ends-1]


def risk_coverage(scores, labels, targets=(1., .95, .90, .80, .70)):
    ends, positives, thresholds = ranking(scores, labels)
    n = len(labels)
    errors = ends - positives
    coverage = ends/n
    risk = errors/ends
    points = []
    for target in targets:
        if not 0 < target <= 1:
            raise ValueError("Coverage targets must be in (0, 1]")
        i = int(np.searchsorted(coverage, target))
        points.append({
            "target": target, "threshold": float(thresholds[i]), "coverage": float(coverage[i]),
            "risk": float(risk[i]), "accepted_accuracy": float(1-risk[i]),
            "rejection_rate": float(1-coverage[i]), "correct_rejected": int(positives[-1]-positives[i]),
            "incorrect_retained": int(errors[i]),
        })
    return {"coverage": coverage.tolist(), "risk": risk.tolist(), "points": points}
