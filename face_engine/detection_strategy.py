"""Bounded SCRFD scale/tile plans in the decoded working-image coordinate space."""
from dataclasses import dataclass
from math import ceil, isfinite
import os

import cv2
import numpy as np

from face_engine.timing import span


BASE_EDGE = 1280
SCALE_EDGES = (640, BASE_EDGE, 1600)


@dataclass(frozen=True)
class DetectionSettings:
    kind: str = "single"
    scales: tuple[int, ...] = (640, BASE_EDGE)
    tile_width: int = 640
    tile_height: int = 640
    overlap: float = .25
    include_full: bool = True
    merge_iou: float = .55
    max_tiles: int = 9
    max_passes: int = 10
    max_work_pixels: int = 8_000_000

    def __post_init__(self):
        if self.kind not in ("single", "multiscale", "tiled", "adaptive"):
            raise ValueError("Unknown SCRFD strategy")
        if (not self.scales or len(set(self.scales)) != len(self.scales)
                or any(type(s) is not int or s not in SCALE_EDGES for s in self.scales)):
            raise ValueError("SCRFD scales must be distinct values from 640, 1280 and 1600")
        if any(type(v) is not int or not 320 <= v <= 1280 or v % 32 for v in (self.tile_width, self.tile_height)):
            raise ValueError("Tile dimensions must be multiples of 32 between 320 and 1280")
        if not isfinite(self.overlap) or not .10 <= self.overlap <= .50:
            raise ValueError("Tile overlap must be between .10 and .50")
        if not isfinite(self.merge_iou) or not .40 <= self.merge_iou <= .85:
            raise ValueError("Cross-pass NMS IoU must be between .40 and .85")
        if not 1 <= self.max_tiles <= 12 or not 1 <= self.max_passes <= 13:
            raise ValueError("Invalid SCRFD tile or pass budget")
        if not BASE_EDGE**2 <= self.max_work_pixels <= 16_000_000:
            raise ValueError("Invalid SCRFD padded-pixel budget")

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        tiles_only = env.get("FACEFIND_SCRFD_TILES_ONLY", "0")
        if tiles_only not in ("0", "1"):
            raise ValueError("FACEFIND_SCRFD_TILES_ONLY must be 0 or 1")
        return cls(
            kind=env.get("FACEFIND_SCRFD_STRATEGY", "single"),
            scales=tuple(map(int, env.get("FACEFIND_SCRFD_SCALES", "640,1280").split(","))),
            tile_width=int(env.get("FACEFIND_SCRFD_TILE_WIDTH", "640")),
            tile_height=int(env.get("FACEFIND_SCRFD_TILE_HEIGHT", "640")),
            overlap=float(env.get("FACEFIND_SCRFD_TILE_OVERLAP", ".25")),
            include_full=tiles_only == "0",
            merge_iou=float(env.get("FACEFIND_SCRFD_MERGE_IOU", ".55")),
            max_tiles=int(env.get("FACEFIND_SCRFD_MAX_TILES", "9")),
            max_passes=int(env.get("FACEFIND_SCRFD_MAX_PASSES", "10")),
            max_work_pixels=int(env.get("FACEFIND_SCRFD_MAX_WORK_PIXELS", "8000000")),
        )


def _origins(length, tile, overlap):
    if length <= tile:
        return (0,)
    # Even spacing ensures the last tile meets the image edge and avoids an
    # almost-duplicate sliver window. Actual hop never exceeds the requested hop.
    span = length - tile
    hop = max(1, int(tile * (1-overlap)))
    gaps = ceil(span/hop)
    return tuple((i*span)//gaps for i in range(gaps+1))


def tiles_for(width, height, tile_width, tile_height, overlap):
    tile_width, tile_height = min(width, tile_width), min(height, tile_height)
    return [(x, y, tile_width, tile_height) for y in _origins(height, tile_height, overlap)
            for x in _origins(width, tile_width, overlap)]


def _shape(width, height, edge):
    if edge is None:
        return width, height
    scale = edge / max(width, height)
    if scale >= 1 and edge <= BASE_EDGE:
        return width, height
    return max(1, int(width * scale)), max(1, int(height * scale))


def _padded(value):
    return ((value+31)//32)*32


@dataclass(frozen=True)
class Pass:
    roi: tuple[int, int, int, int]
    edge: int | None
    kind: str

    @property
    def pixels(self):
        width, height = _shape(*self.roi[2:], self.edge)
        return _padded(width)*_padded(height)


def map_detection(row, roi, content_size, pad_left=0, pad_top=0):
    """Transform XYXY boxes and all five landmarks, preserving the winning set."""
    x, y, width, height = roi
    sx, sy = content_size[0]/width, content_size[1]/height
    corners = np.array(row["bbox"], dtype=np.float64).reshape(2, 2)
    corners -= (pad_left, pad_top)
    corners /= (sx, sy)
    corners = np.clip(corners, (0, 0), (width, height))
    (left, top), (right, bottom) = corners
    if right <= left or bottom <= top:
        return None
    landmarks = np.asarray(row["landmarks"], dtype=np.float64).reshape(5, 2)
    landmarks = (landmarks - (pad_left, pad_top)) / (sx, sy) + (x, y)
    return {"bbox": [left+x, top+y, right-left, bottom-top],
            "landmarks": landmarks.ravel().tolist(), "confidence": float(row["confidence"])}


def _predict(image, job, infer):
    x, y, width, height = job.roi
    view = image[y:y+height, x:x+width]
    target = _shape(width, height, job.edge)
    with span("detector_resize"):
        if target != (width, height):
            mode = cv2.INTER_AREA if target[0] < width else cv2.INTER_LINEAR
            view = cv2.resize(view, target, interpolation=mode)
    with span("detector_padding"):
        w, h = target
        if (_padded(w), _padded(h)) != target:
            padded = np.zeros((_padded(h), _padded(w), 3), dtype=view.dtype)
            padded[:h, :w] = view
            view = padded
    raw = infer(view)
    with span("landmark_and_box_mapping"):
        return [mapped for row in raw if (mapped := map_detection(row, job.roi, target)) is not None]


def merge_detections(passes, threshold):
    """Greedy score NMS across passes only. Equal scores keep pass/row order."""
    rows = [(index, row) for index, values in enumerate(passes) for row in values]
    if len(passes) <= 1 or not rows:
        return [row for _, row in rows], 0
    ordered = sorted(rows, key=lambda item: -item[1]["confidence"])
    source = np.asarray([index for index, _ in ordered])
    boxes = np.asarray([row["bbox"] for _, row in ordered], dtype=np.float64)
    lower = boxes[:, :2]
    upper = lower + boxes[:, 2:]
    area = boxes[:, 2]*boxes[:, 3]
    active = np.ones(len(ordered), dtype=bool)
    retained = []
    for i, (index, row) in enumerate(ordered):
        if not active[i]:
            continue
        retained.append(row)
        remaining = np.flatnonzero(active[i+1:] & (source[i+1:] != index)) + i+1
        intersection = np.maximum(np.minimum(upper[i], upper[remaining])
                                  - np.maximum(lower[i], lower[remaining]), 0).prod(axis=1)
        union = area[i]+area[remaining]-intersection
        suppressed = (intersection > 0) & (intersection >= threshold*union)
        active[remaining[suppressed]] = False
    return retained, len(rows)-len(retained)


def run_strategy(image, settings, primary, infer):
    """Select a bounded plan, using the legacy full pass for budget fallback."""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("SCRFD expects a BGR uint8 raster")
    h, w = image.shape[:2]
    if min(h, w) == 0 or max(h, w) > min(8192, 1280*min(h, w)) or h*w > 16_000_000:
        raise ValueError("SCRFD working image exceeds the supported dimensions")
    full = Pass((0, 0, w, h), BASE_EDGE, "full")
    passes = []
    used = []
    reason = None

    def execute(job):
        rows = primary(image) if job == full else _predict(image, job, infer)
        for row in rows:
            row["provenance"] = {"model": "scrfd_10g_kps", "pass": job.kind, "long_edge": job.edge, "roi": job.roi}
        passes.append(rows)
        used.append(job)
        return rows

    def tile_plan():
        return [Pass(tile, None, "tile") for tile in
                tiles_for(w, h, settings.tile_width, settings.tile_height, settings.overlap)
                if tile != full.roi]

    if settings.kind == "adaptive":
        first = execute(full)
        median = np.median([r["bbox"][3] for r in first]) if first else 0
        max_fraction = max((r["bbox"][3]/h for r in first), default=0)
        if max(w, h) > BASE_EDGE and (len(first) < 3 or median <= 40):
            plan = tile_plan()
        elif max(w, h) >= 720 and (not first or median <= 36) and max_fraction < .40:
            plan = [Pass(full.roi, 1600, "scale")]
        else:
            plan = []
    elif settings.kind == "tiled":
        tiles = tile_plan()
        plan = ([full] if settings.include_full or not tiles else []) + tiles
    elif settings.kind == "multiscale":
        # Deduplicate identical raster shapes and prefer the legacy 1280 pass
        # when it is part of the plan.
        plan, seen = [], set()
        for edge in sorted(settings.scales, key=lambda s: s != BASE_EDGE):
            shape = _shape(w, h, edge)
            if shape not in seen:
                plan.append(full if edge == BASE_EDGE else Pass(full.roi, edge, "scale"))
                seen.add(shape)
    else:
        plan = [full]

    combined = used + plan
    if (sum(job.kind == "tile" for job in combined) > settings.max_tiles or
            len(combined) > settings.max_passes or sum(job.pixels for job in combined) > settings.max_work_pixels):
        reason = "budget_single_fallback"
        plan = [] if used else [full]
    for job in plan:
        execute(job)
    with span("detector_cross_pass_nms"):
        results, removed = merge_detections(passes, settings.merge_iou)
    return results, {"calls": len(used), "pixels": sum(job.pixels for job in used),
                     "suppressed": removed, "fallback": reason}
