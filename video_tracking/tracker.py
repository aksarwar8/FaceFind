"""Geometry-only online trackers with temporary IDs."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .association import assign, iou_matrix


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float = 1.0
    class_scores: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        x1, y1, x2, y2 = self.box
        if not all(isfinite(x) for x in (*self.box, self.score)) or x1 >= x2 or y1 >= y2:
            raise ValueError("Detection must be a finite positive-area XYXY box")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")
        if (len(self.class_scores) > 80 or len(dict(self.class_scores)) != len(self.class_scores)
                or any(not isinstance(label, str) or not label or len(label) > 64 or not 0 <= score <= 1
                       for label, score in self.class_scores)):
            raise ValueError("Invalid object category scores")


@dataclass(frozen=True)
class TrackerConfig:
    mode: str = "greedy"
    iou: float = .20
    max_age: float = .40
    minimum_hits: int = 2
    motion_sigma: float = 65.0
    high_score: float = .65
    low_score: float = .25
    capacity: int = 128

    def __post_init__(self):
        if self.mode not in ("framewise", "greedy", "hungarian", "sort", "two_stage"):
            raise ValueError("Unknown tracker")
        if not 0 < self.iou <= 1 or not .01 <= self.max_age <= 10:
            raise ValueError("Invalid association threshold or max age")
        if not 0 < self.motion_sigma <= 10000 or not 0 <= self.low_score <= self.high_score <= 1:
            raise ValueError("Invalid tracker noise or score gate")
        if type(self.minimum_hits) is not int or not 1 <= self.minimum_hits <= 100:
            raise ValueError("Invalid confirmation hits")
        if type(self.capacity) is not int or not 1 <= self.capacity <= 1024:
            raise ValueError("Invalid tracker capacity")


@dataclass(frozen=True)
class TrackOutput:
    track_id: int
    box: tuple[float, float, float, float]
    observed: bool
    lifecycle: str
    uncertainty: float | None
    detection: Detection | None = None
    category: str | None = None
    category_score: float | None = None


class BoxMotion:
    """Constant velocity in center, width and height with white acceleration noise."""
    H = np.eye(4, 8)
    R = np.eye(4) * 9.0
    I = np.eye(8)

    @staticmethod
    def measure(box):
        x1, y1, x2, y2 = box
        return np.array([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])

    def __init__(self, box, sigma):
        self.mean = np.r_[self.measure(box), np.zeros(4)]
        self.cov = np.diag([9.0]*4 + [10000.0]*4)
        self.sigma = sigma

    def predict(self, dt):
        transition = self.I.copy()
        transition[:4, 4:] = dt*np.eye(4)
        control = np.vstack((dt**2/2*np.eye(4), dt*np.eye(4)))
        self.mean = transition @ self.mean
        self.cov = transition @ self.cov @ transition.T + self.sigma**2*(control @ control.T)
        self._constrain()

    def update(self, box):
        innovation_cov = self.H @ self.cov @ self.H.T + self.R
        gain = np.linalg.solve(innovation_cov, (self.cov @ self.H.T).T).T
        self.mean += gain @ (self.measure(box)-self.H @ self.mean)
        residual = self.I-gain @ self.H
        self.cov = residual @ self.cov @ residual.T + gain @ self.R @ gain.T
        self._constrain()

    def compensate(self, matrix):
        linear = matrix[:, :2]
        change = np.zeros((8, 8))
        for index in (0, 4):
            change[index:index+2, index:index+2] = linear
            change[index+2:index+4, index+2:index+4] = np.abs(linear)
        self.mean = change @ self.mean
        self.mean[:2] += matrix[:, 2]
        self.cov = change @ self.cov @ change.T
        self._constrain()

    def _constrain(self):
        for index in (2, 3):
            if self.mean[index] < 1:
                self.mean[index] = 1
                self.mean[index+4] = max(0, self.mean[index+4])
        self.cov = (self.cov+self.cov.T)/2

    @property
    def box(self):
        cx, cy, w, h = self.mean[:4]
        return (float(cx-w/2), float(cy-h/2), float(cx+w/2), float(cy+h/2))


@dataclass
class _Track:
    track_id: int
    last_box: tuple
    last_seen: float
    motion: BoxMotion | None
    hits: int = 1
    lifecycle: str = "tentative"
    observed: bool = True
    detection: Detection | None = None

    @property
    def box(self):
        return self.motion.box if self.motion else self.last_box


class Tracker:
    def __init__(self, config):
        self.config = config
        self.tracks = []
        self.clock = None
        self.next_id = 1
        self.removed = 0
        self.peak_active = 0

    def _allocate_id(self):
        value = self.next_id
        self.next_id += 1
        return value

    def _match(self, indices, detections):
        scores = iou_matrix([self.tracks[i].box for i in indices], [d.box for d in detections])
        method = "greedy" if self.config.mode == "greedy" else "hungarian"
        pairs, lost, unused = assign(scores, self.config.iou, method)
        return [(indices[i], j) for i, j in pairs], [indices[i] for i in lost], unused

    def _expire(self, time):
        retained = [track for track in self.tracks if time-track.last_seen <= self.config.max_age+1e-9]
        self.removed += len(self.tracks)-len(retained)
        self.tracks = retained

    @property
    def active_ids(self):
        return {track.track_id for track in self.tracks}

    def step(self, time, detections, *, camera_transform=None):
        """None means detection was unscheduled. An empty list means an observed miss."""
        if not isfinite(time) or time < 0 or (self.clock is not None and time <= self.clock):
            raise ValueError("Tracker time must be finite and strictly increasing")
        if detections is not None and len(detections) > self.config.capacity:
            raise ValueError("Detection count exceeds tracker capacity")
        dt = 0 if self.clock is None else time-self.clock
        self.clock = time
        high = [d for d in (detections or ()) if d.score >= self.config.high_score]
        if self.config.mode == "framewise":
            return [TrackOutput(self._allocate_id(), d.box, True, "confirmed", None, d) for d in high]
        self._expire(time)
        for track in self.tracks:
            track.observed = False
            track.detection = None
            if track.motion:
                track.motion.predict(dt)
                if camera_transform is not None:
                    track.motion.compensate(camera_transform)
        if detections is not None:
            self._observe(time, detections, high)
        self.peak_active = max(self.peak_active, len(self.tracks))
        return [TrackOutput(t.track_id, t.box, t.observed, t.lifecycle,
                            float(np.sqrt(t.motion.cov[0, 0]+t.motion.cov[1, 1])) if t.motion else None,
                            t.detection)
                for t in self.tracks if t.lifecycle != "tentative"]

    def _observe(self, time, detections, high):
        pairs, lost, unused = self._match(list(range(len(self.tracks))), high)
        matched = [(i, high[j]) for i,j in pairs]
        if self.config.mode == "two_stage":
            medium = [d for d in detections if self.config.low_score <= d.score < self.config.high_score]
            established = [i for i in lost if self.tracks[i].lifecycle == "confirmed"]
            backup, _, _ = self._match(established, medium)
            matched.extend((i, medium[j]) for i,j in backup)
        used = {index for index, _ in matched}
        for i, detection in matched:
            t = self.tracks[i]
            t.last_box = detection.box
            t.last_seen = time
            t.observed = True
            t.detection = detection
            t.hits += 1
            if t.motion:
                t.motion.update(detection.box)
            if t.hits >= self.config.minimum_hits:
                t.lifecycle = "confirmed"
        retained = []
        for i, track in enumerate(self.tracks):
            if i in used:
                retained.append(track)
            elif track.lifecycle != "tentative":
                track.lifecycle = "lost"
                retained.append(track)
            else:
                self.removed += 1
        if len(retained)+len(unused) > self.config.capacity:
            raise ValueError("Live track count exceeds tracker capacity")
        for i in unused:
            d = high[i]
            move = self.config.mode in ("sort", "two_stage")
            life = "confirmed" if self.config.minimum_hits == 1 else "tentative"
            retained.append(_Track(self._allocate_id(), d.box, time,
                                   BoxMotion(d.box, self.config.motion_sigma) if move else None,
                                   lifecycle=life, detection=d))
        self.tracks = retained
