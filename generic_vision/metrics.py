"""Classification and binary segmentation counters with explicit support."""
import numpy as np


def confusion(truth, prediction, classes, *, ignore=False):
    target, predicted = np.asarray(truth), np.asarray(prediction)
    if target.shape != predicted.shape:
        raise ValueError("Prediction and target shapes differ")
    if ignore:
        keep = target != -1
        target, predicted = target[keep], predicted[keep]
    if ((target < 0) | (target >= classes) | (predicted < 0) | (predicted >= classes)).any():
        raise ValueError("Class index out of range")
    return np.bincount((classes*target+predicted).ravel(), minlength=classes**2).reshape(classes, classes)


def ratio(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def mean_defined(values):
    present = [x for x in values if x is not None]
    return float(np.mean(present)) if present else None


def summarize(matrix):
    matrix = np.asarray(matrix)
    truth, pred, hits = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    precision = [ratio(tp, b) for tp, b in zip(hits, pred, strict=True)]
    recall = [ratio(tp, a) for tp, a in zip(hits, truth, strict=True)]
    f1 = [ratio(2*tp, a+b) for tp, a, b in zip(hits, truth, pred, strict=True)]
    iou = [ratio(tp, a+b-tp) for tp, a, b in zip(hits, truth, pred, strict=True)]
    return {"confusion": matrix.tolist(), "support": truth.tolist(), "accuracy": ratio(hits.sum(), truth.sum()),
            "precision": precision, "recall": recall, "f1": f1,
            "macro_f1": mean_defined(f1),
            "weighted_f1": ratio(sum(count*(value or 0.) for count, value in zip(truth, f1)), truth.sum()),
            "iou": iou, "mean_iou": mean_defined(iou)}
