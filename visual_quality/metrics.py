"""Probability scores, calibration bins and tie-aware discrimination."""
import numpy as np

from .models import as_logits, binary_loss
from .selective import ranking


def probability_metrics(probabilities, labels, bins=10, *, curves=False):
    p, y = np.asarray(probabilities), np.asarray(labels)
    if (p.ndim != 1 or y.shape != p.shape or not len(p) or not np.isfinite(p).all()
            or not ((0 <= p) & (p <= 1)).all() or not np.isin(y, (0, 1)).all() or bins < 1):
        raise ValueError("Expected bounded probabilities and aligned binary labels")
    index = np.minimum((p*bins).astype(int), bins-1)
    counts = np.bincount(index, minlength=bins)
    p_sum = np.bincount(index, weights=p, minlength=bins)
    y_sum = np.bincount(index, weights=y, minlength=bins)
    gap = np.abs(p_sum - y_sum)
    occupied = counts > 0
    result = {"n": len(y), "positives": int(y.sum()), "accuracy_at_half": float(np.mean((p >= .5) == y)),
              "brier": float(np.mean((p-y)**2)), "nll": binary_loss(as_logits(p), y),
              "ece": float(gap.sum()/len(y)), "mce": float(np.max(gap[occupied]/counts[occupied])),
              "roc_auc": None, "average_precision": None}
    if curves:
        result["bins"] = [
            {"lower": i/bins, "upper": (i+1)/bins, "count": int(count),
             "mean_probability": float(p_sum[i]/count) if count else None,
             "correct_fraction": float(y_sum[i]/count) if count else None}
            for i, count in enumerate(counts)
        ]
    if 0 < y.sum() < len(y):
        ends, positives, _ = ranking(p, y)
        tpr = np.r_[0., positives/positives[-1]]
        negatives = ends - positives
        fpr = np.r_[0., negatives/negatives[-1]]
        precision = np.r_[1., positives/ends]
        result["roc_auc"] = float(np.trapz(tpr, fpr))
        result["average_precision"] = float(np.diff(tpr) @ precision[1:])
        if curves:
            result.update(roc={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                          pr={"recall": tpr.tolist(), "precision": precision.tolist()})
    return result
