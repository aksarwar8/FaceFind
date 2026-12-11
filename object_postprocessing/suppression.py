"""Bounded postprocessing on fixed generic-object candidate geometry."""
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from video_tracking.association import iou_matrix


def checked_boxes(boxes):
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
            or (boxes[:, 2:] <= boxes[:, :2]).any() or (np.abs(boxes) > 1e9).any()):
        raise ValueError("Expected finite positive-area XYXY boxes in raster-scale coordinates")
    return boxes


@dataclass(frozen=True)
class Config:
    method: str = "hard"
    floor: float = .10
    overlap: float = .60
    sigma: float = .50
    capacity: int = 128
    input_limit: int = 4096

    def __post_init__(self):
        if (self.method not in ("native", "hard", "linear", "gaussian", "diou")
                or not 0 <= self.floor <= 1 or not 0 < self.overlap <= 1
                or not isfinite(self.sigma) or self.sigma <= 0
                or type(self.capacity) is not int or not 1 <= self.capacity <= 1024
                or type(self.input_limit) is not int or not 1 <= self.input_limit <= 4096):
            raise ValueError("Invalid suppression configuration")


@dataclass(frozen=True)
class Selection:
    indices: np.ndarray
    scores: np.ndarray
    comparisons: int | None


def _diou(chosen, others, overlap):
    center_difference = (chosen[:2] + chosen[2:] - others[:, :2] - others[:, 2:]) / 2.
    enclosing = np.maximum(chosen[2:], others[:, 2:]) - np.minimum(chosen[:2], others[:, :2])
    return overlap - (center_difference**2).sum(axis=1) / (enclosing**2).sum(axis=1)


def suppress(boxes, scores, classes, config=Config()):
    """Return original row indices and ranking scores. Raw input scores remain intact."""
    if len(boxes) > config.input_limit:
        raise ValueError("Suppression input limit exceeded")
    boxes = checked_boxes(boxes)
    scores = np.asarray(scores)
    classes = np.asarray(classes)
    if (scores.shape != (len(boxes),) or classes.shape != (len(boxes),)
            or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()):
        raise ValueError("Expected aligned classes and scores in [0,1]")
    candidates = np.flatnonzero(scores >= config.floor)
    if config.method == "native":
        retained = boxes[candidates]
        xywh = np.column_stack((retained[:, :2], retained[:, 2:] - retained[:, :2]))
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores[candidates].tolist(), 0., config.overlap)
        keep = candidates[np.asarray(keep, dtype=int).ravel()[:config.capacity]]
        return Selection(keep, scores[keep].astype(float), None)

    adjusted = scores.astype(float)
    selected, comparisons = [], 0
    while len(candidates) and len(selected) < config.capacity:
        position = int(np.argmax(adjusted[candidates]))
        pivot = candidates[position]
        selected.append(pivot)
        candidates = np.delete(candidates, position)
        comparable = candidates[classes[candidates] == classes[pivot]]
        comparisons += len(comparable)
        if not len(comparable):
            continue
        iou = iou_matrix(boxes[pivot:pivot+1], boxes[comparable])[0]
        if config.method in ("hard", "diou"):
            criterion = iou if config.method == "hard" else _diou(boxes[pivot], boxes[comparable], iou)
            candidates = candidates[~np.isin(candidates, comparable[criterion > config.overlap])]
            continue
        if config.method == "linear":
            adjusted[comparable] *= np.where(iou > config.overlap, 1-iou, 1.)
        else:
            adjusted[comparable] *= np.exp(-iou**2 / config.sigma)
        candidates = candidates[(adjusted[candidates] >= config.floor) & (adjusted[candidates] > 0)]
    keep = np.asarray(selected, dtype=int)
    return Selection(keep, adjusted[keep], comparisons)
