"""Adapter for the pinned FoundationVision tracker with a local compatibility shim."""
from math import isfinite
from types import SimpleNamespace

import numpy as np

from .tracker import TrackOutput


def inclusive_iou(left, right):
    """Match cython_bbox's inclusive-pixel XYXY convention."""
    left = np.asarray(left, dtype=float).reshape(-1, 4)
    right = np.asarray(right, dtype=float).reshape(-1, 4)
    start = np.maximum(left[:, None, :2], right[None, :, :2])
    end = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection = np.maximum(0, end - start + 1).prod(axis=2)
    area_left = (left[:, 2:] - left[:, :2] + 1).prod(axis=1)
    area_right = (right[:, 2:] - right[:, :2] + 1).prod(axis=1)
    return intersection / (area_left[:, None] + area_right[None, :] - intersection)


class ByteTrack:
    """Use the upstream update and Kalman code on source-frame XYXY and scores."""
    def __init__(self, config, fps, *, engine_type=None):
        if engine_type is None:
            try:
                from facefind_bytetrack_reference.byte_tracker import BYTETracker as engine_type
            except ImportError as error:
                raise RuntimeError("Prepare the pinned ByteTrack source and LAP as documented for Phase 4") from error
        self.capacity = config.capacity
        args = SimpleNamespace(track_thresh=config.high_score, track_buffer=round(30 * config.max_age),
                               match_thresh=.8, mot20=False)
        self.engine = engine_type(args, frame_rate=fps)
        self.ids = {}
        self.next_id = 1
        self.removed = self.peak_active = 0
        self.clock = None

    @property
    def active_ids(self):
        return set(self.ids.values())

    def step(self, time, detections):
        if not isfinite(time) or time < 0 or (self.clock is not None and time <= self.clock):
            raise ValueError("Tracker time must be finite and strictly increasing")
        detections = detections or ()
        if len(detections) > self.capacity:
            raise ValueError("Detection count exceeds tracker capacity")
        self.clock = time
        array = np.asarray([(*d.box, d.score) for d in detections], dtype=float).reshape(-1, 5)
        # Unit scale preserves coordinates and the upstream five-column NumPy path.
        previously_removed = len(self.engine.removed_stracks)
        outputs = self.engine.update(array, (1, 1), (1, 1))
        # Upstream uses removal records for the subsequent update only.
        self.engine.removed_stracks = self.engine.removed_stracks[previously_removed:]
        active = {t.track_id for t in self.engine.tracked_stracks + self.engine.lost_stracks}
        if len(active) > self.capacity:
            raise ValueError("Live track count exceeds tracker capacity")
        retained = {key: value for key, value in self.ids.items() if key in active}
        self.removed += len(self.ids) - len(retained)
        self.ids = retained
        self.peak_active = max(self.peak_active, len(active))
        rows = []
        for track in outputs:
            if track.track_id not in self.ids:
                self.ids[track.track_id] = self.next_id
                self.next_id += 1
            rows.append(TrackOutput(self.ids[track.track_id], tuple(map(float, track.tlbr)),
                                    True, "confirmed", None))
        return rows
