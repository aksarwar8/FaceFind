"""Interpretable source-raster and crop statistics for generic detections."""
from math import ceil, floor

import cv2
import numpy as np


BLUR = ("laplacian_var", "gradient_mean", "tenengrad", "gradient_anisotropy")
EXPOSURE = ("luma_mean", "luma_std", "dark_fraction", "bright_fraction", "p90_p10", "local_contrast")
DEGRADATION = ("noise_proxy", "blockiness")
PIXEL = BLUR + EXPOSURE + DEGRADATION
RESOLUTION = ("image_width", "image_height", "crop_width", "crop_height", "box_fraction", "boundary_touch")
OUTPUT = ("confidence", "class_margin")
GROUPS = {
    "confidence": ("confidence",),
    "blur": tuple(prefix + key for prefix in ("image_", "crop_") for key in BLUR),
    "exposure_contrast": tuple(prefix + key for prefix in ("image_", "crop_") for key in EXPOSURE),
    "resolution": RESOLUTION,
}
GROUPS["quality"] = tuple(prefix + key for prefix in ("image_", "crop_") for key in PIXEL) + RESOLUTION
GROUPS["combined"] = OUTPUT + GROUPS["quality"]


def luminance(image):
    """Accept grayscale or BGR uint8, or finite floating-point pixels in [0, 1]."""
    x = np.asarray(image)
    if x.ndim == 3 and x.shape[2] == 1:
        x = x[:, :, 0]
    if not x.size or (x.ndim != 2 and (x.ndim != 3 or x.shape[2] != 3)):
        raise ValueError("Expected a nonempty grayscale or BGR raster")
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255
    elif np.issubdtype(x.dtype, np.floating) and np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1:
        x = x.astype(np.float32)
    else:
        raise ValueError("Expected uint8 or finite normalized float pixels")
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x


def _blockiness(gray):
    contrasts = []
    for axis in (gray, gray.T):
        delta = np.abs(np.diff(axis, axis=1))
        if delta.shape[1] >= 8:
            boundary = np.arange(7, delta.shape[1], 8)
            other = np.ones(delta.shape[1], dtype=bool)
            other[boundary] = False
            contrasts.append(delta[:, boundary].mean() - delta[:, other].mean())
    return float(np.mean(contrasts)) if contrasts else 0.


def pixel_features(gray):
    """Compute statistics on validated float32 luminance without resizing."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=1/8)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=1/8)
    xx, yy, xy = np.mean(dx * dx), np.mean(dy * dy), np.mean(dx * dy)
    energy = float(xx + yy)
    low, high = np.percentile(gray, (10, 90))
    local_mean = cv2.boxFilter(gray, -1, (7, 7))
    local_square = cv2.boxFilter(gray * gray, -1, (7, 7))
    residue = gray - cv2.medianBlur(gray, 3)
    values = (
        lap.var(), cv2.magnitude(dx, dy).mean(), energy,
        min(1., float(np.hypot(xx - yy, 2 * xy)) / energy) if energy > 1e-12 else 0.,
        gray.mean(), gray.std(), np.mean(gray <= .05), np.mean(gray >= .95),
        high - low, np.sqrt(np.maximum(0, local_square - local_mean**2)).mean(),
        1.4826 * np.median(np.abs(residue - np.median(residue))), _blockiness(gray),
    )
    return dict(zip(PIXEL, map(float, values)))


def quality_features(image, detections):
    """Return global features and one ordered row per original detection."""
    gray = luminance(image)
    height, width = gray.shape
    global_stats = pixel_features(gray)
    shared = {"image_width": width, "image_height": height}
    shared.update(("image_" + key, val) for key, val in global_stats.items())
    rows = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        left, right = max(0, floor(x1)), min(width, ceil(x2))
        top, bottom = max(0, floor(y1)), min(height, ceil(y2))
        crop_width, crop_height = max(0, right - left), max(0, bottom - top)
        overlap = max(0., min(width, x2) - max(0., x1)) * max(0., min(height, y2) - max(0., y1))
        crop = pixel_features(gray[top:bottom, left:right]) if overlap else dict.fromkeys(PIXEL, 0.)
        scores = sorted((score for _, score in det.class_scores), reverse=True)
        rows.append({
            **shared, **{"crop_" + key: val for key, val in crop.items()},
            "crop_width": crop_width if overlap else 0, "crop_height": crop_height if overlap else 0,
            "box_fraction": overlap / (width * height),
            "boundary_touch": int(x1 <= 0 or y1 <= 0 or x2 >= width or y2 >= height),
            "confidence": det.score, "class_margin": scores[0] - scores[1] if len(scores) >= 2 else 0.,
        })
    return shared, rows
