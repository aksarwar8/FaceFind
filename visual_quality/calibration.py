"""Calibration maps fitted exclusively on independent calibration sources."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .models import binary_loss, fit_logistic, predict_logits, require_split


def isotonic(logits, labels):
    """Pool adjacent violations on weighted, unique score levels."""
    values, index, counts = np.unique(logits, return_inverse=True, return_counts=True)
    totals = np.bincount(index, weights=labels)
    blocks = []
    for i, (count, total) in enumerate(zip(counts, totals)):
        blocks.append((i, i+1, int(count), float(total)))
        while len(blocks) >= 2:
            a, b = blocks[-2:]
            if a[3]/a[2] <= b[3]/b[2]:
                break
            blocks[-2:] = [(a[0], b[1], a[2]+b[2], a[3]+b[3])]
    probabilities = np.empty(len(values))
    for lo, hi, count, total in blocks:
        probabilities[lo:hi] = total/count
    return {"type": "isotonic", "x": values.tolist(), "y": probabilities.tolist()}


def fit_calibration(model, calibration, training, development):
    require_split(calibration, "calibration", training, development)
    y = np.asarray(calibration.labels)
    z = predict_logits(model, calibration.matrix(model["features"]))
    maps = {"platt": {"type": "platt", "weights": fit_logistic(z[:, None], y, .001).tolist()}}
    if model["type"] in ("mlp", "logistic"):
        solved = minimize_scalar(lambda log_t: binary_loss(z / np.exp(log_t), y),
                                 bounds=(-4, 4), method="bounded")
        maps["temperature"] = {"type": "temperature", "temperature": float(np.exp(solved.x))}
    if len(y) >= 1000 and min(y.sum(), len(y)-y.sum()) >= 100 and len(set(calibration.sources)) >= 30:
        maps["isotonic"] = isotonic(z, y)
    return maps


def calibrate(mapping, logits):
    if mapping["type"] == "platt":
        slope, offset = mapping["weights"]
        return expit(slope*logits + offset)
    if mapping["type"] == "temperature":
        return expit(logits / mapping["temperature"])
    if mapping["type"] == "isotonic":
        return np.interp(logits, mapping["x"], mapping["y"])
    raise ValueError("Unknown calibration map")
