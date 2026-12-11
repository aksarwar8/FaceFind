"""Experimental geometry assignment, separate from detection benchmark matching."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from video_tracking.association import assign, iou_matrix
from .suppression import checked_boxes


@dataclass(frozen=True)
class Assignment:
    pairs: list
    unmatched_predictions: list
    unmatched_targets: list
    summed_iou: float
    matrix_shape: tuple


def solve(ious, prediction_scores, eligible, threshold=.50, method="gated"):
    matrix = np.asarray(ious, dtype=float)
    scores, mask = np.asarray(prediction_scores, dtype=float), np.asarray(eligible, dtype=bool)
    if (matrix.ndim != 2 or max(matrix.shape) > 500 or mask.shape != matrix.shape
            or scores.shape != (matrix.shape[0],) or not np.isfinite(matrix).all()
            or not np.isfinite(scores).all() or ((matrix < 0) | (matrix > 1)).any()
            or ((scores < 0) | (scores > 1)).any() or not 0 < threshold <= 1):
        raise ValueError("Invalid or oversized assignment matrix")
    n, m = matrix.shape
    allowed = mask & (matrix >= threshold)
    gated = np.where(mask, matrix, -1.)
    dimensions = (n, m)
    if method in ("iou", "gated"):
        pairs, _, _ = assign(gated, threshold, "greedy" if method == "iou" else "hungarian")
        if method == "gated":
            dimensions = (n, n+m)
    elif method == "hungarian":
        # Solve maximum total IoU, then veto ineligible assigned edges.
        left, right = linear_sum_assignment(-matrix)
        pairs = [(int(i), int(j)) for i, j in zip(left, right) if allowed[i, j]]
    elif method == "confidence":
        available = np.ones(m, dtype=bool)
        pairs = []
        for i in np.argsort(-scores, kind="stable"):
            choices = np.flatnonzero(allowed[i] & available)
            if len(choices):
                j = int(choices[np.argmax(matrix[i, choices])])
                available[j] = False
                pairs.append((int(i), j))
    else:
        raise ValueError("Unknown assignment method")
    pairs = sorted(pairs)
    left, right = {i for i, _ in pairs}, {j for _, j in pairs}
    return Assignment(pairs, [i for i in range(n) if i not in left], [j for j in range(m) if j not in right],
                      sum(float(matrix[i, j]) for i, j in pairs), dimensions)


def assign_objects(predictions, targets, method="gated", threshold=.50):
    if max(len(predictions), len(targets)) > 500:
        raise ValueError("Assignment input limit exceeded")
    p, t = [checked_boxes([row["box"] for row in seq]) for seq in (predictions, targets)]
    left = np.asarray([row["class"] for row in predictions], dtype=object)
    right = np.asarray([row["class"] for row in targets], dtype=object)
    return solve(iou_matrix(p, t), [row["score"] for row in predictions], left[:, None] == right,
                 threshold, method)
