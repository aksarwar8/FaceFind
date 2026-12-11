"""Geometry and deterministic, gated detection-to-track assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(left, right):
    a = np.asarray(left, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(right, dtype=np.float64).reshape(-1, 4)
    xy = np.maximum(a[:, None, :2], b[None, :, :2])
    end = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersections = np.maximum(end - xy, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersections
    return np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)


def assign(scores, threshold, method="hungarian"):
    """Maximize valid matches before IoU, or use greedy score order."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    n, m = scores.shape
    if method == "greedy":
        valid = list(zip(*np.where(scores >= threshold)))
        valid.sort(key=lambda pair: (-scores[pair], *pair))
        used_left, used_right, pairs = set(), set(), []
        for i, j in valid:
            if i not in used_left and j not in used_right:
                pairs.append((int(i), int(j)))
                used_left.add(i)
                used_right.add(j)
    elif method == "hungarian":
        cost = np.zeros((n, m+n))
        cost[:, :m] = np.where(scores >= threshold, -(1+min(n,m)) - scores, 1)
        pairs = [(int(i), int(j)) for i,j in zip(*linear_sum_assignment(cost))
                 if j < m and scores[i, j] >= threshold]
        used_left = {i for i, _ in pairs}
        used_right = {j for _, j in pairs}
    else:
        raise ValueError("Unknown association method")
    return sorted(pairs), [i for i in range(n) if i not in used_left], [j for j in range(m) if j not in used_right]
