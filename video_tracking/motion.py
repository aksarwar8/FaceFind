"""Conservative inter-frame similarity estimation using background ORB features."""
from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionEstimate:
    matrix: np.ndarray | None
    reason: str
    matches: int = 0
    inliers: int = 0
    error: float | None = None


def estimate_similarity(before, after, shape):
    count = len(before)
    if count < 12:
        return MotionEstimate(None, "insufficient_matches", count)
    matrix, mask = cv2.estimateAffinePartial2D(
        before, after, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=2000)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return MotionEstimate(None, "invalid_transform", count)
    keep = mask.ravel().astype(bool)
    inliers = int(keep.sum())
    if inliers < 10 or inliers / count < .55:
        return MotionEstimate(None, "weak_consensus", count, inliers)
    height, width = shape
    first, second = before[keep], after[keep]
    span = np.ptp(first, axis=0) / (width, height)
    center = np.array([width, height]) / 2
    shift = np.linalg.norm(matrix[:, :2] @ center + matrix[:, 2] - center)
    scale = hypot(*matrix[:, 0])
    angle = abs(np.arctan2(matrix[1, 0], matrix[0, 0]))
    if (span.min() < .25 or np.linalg.matrix_rank(first - first.mean(axis=0)) < 2
            or not .75 <= scale <= 1.30 or angle > np.deg2rad(25)
            or shift > .35 * hypot(width, height)):
        return MotionEstimate(None, "implausible_or_local_transform", count, inliers)
    residual = first @ matrix[:, :2].T + matrix[:, 2] - second
    error = float(np.median(np.linalg.norm(residual, axis=1)))
    if error > 1.8:
        return MotionEstimate(None, "high_residual", count, inliers, error)
    return MotionEstimate(matrix, "applied", count, inliers, error)


class CameraMotion:
    """Keep features from one frame. Rejected fits fall back to uncompensated motion."""
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=900, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.previous = None

    def step(self, image, boxes=()):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        mask = np.full_like(gray, 255)
        for x1, y1, x2, y2 in boxes:
            left, top, right, bottom = np.round((x1 - 6, y1 - 6, x2 + 6, y2 + 6)).astype(int)
            mask[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 0
        points, descriptors = self.orb.detectAndCompute(gray, mask)
        previous = self.previous
        self.previous = (gray.shape, points, descriptors)
        if previous is None:
            return MotionEstimate(None, "first_frame")
        shape, old_points, old_desc = previous
        if gray.shape != shape:
            return MotionEstimate(None, "size_change")
        if old_desc is None or descriptors is None or len(old_desc) < 2 or len(descriptors) < 2:
            return MotionEstimate(None, "insufficient_features")
        reverse = {match.queryIdx: match.trainIdx for match in self.matcher.match(descriptors, old_desc)}
        matches = [first for first, second in self.matcher.knnMatch(old_desc, descriptors, k=2)
                   if first.distance < .75 * second.distance and reverse[first.trainIdx] == first.queryIdx]
        before = np.array([old_points[m.queryIdx].pt for m in matches], np.float32)
        after = np.array([points[m.trainIdx].pt for m in matches], np.float32)
        return estimate_similarity(before, after, shape)
