"""Generic observation adapters for procedural video and box fixtures."""
import json
from typing import Protocol

import cv2

from .tracker import Detection
from .video import Frame, local_file


class Detector(Protocol):
    def preprocess(self, frame: Frame): ...
    def detect(self, prepared) -> list[Detection]: ...


class GreenComponents:
    """Detect same-color generic objects without category or appearance association."""
    def preprocess(self, frame):
        hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, (43, 100, 45), (85, 255, 255)), hsv[:, :, 2]

    def detect(self, prepared):
        mask, value = prepared
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        detections = []
        for label in range(1, count):
            x,y,w,h,area = (int(k) for k in stats[label])
            if area < 36:
                continue
            component = labels[y:y+h, x:x+w] == label
            intensity = value[y:y+h, x:x+w][component].mean()
            score = .90 if intensity >= 165 and area >= 120 else .45
            detections.append(Detection((x,y,x+w,y+h),score))
        return detections


class JsonlDetections:
    """Optional local precomputed boxes, ordered by zero-based frame index."""
    def __init__(self, path):
        self.path = local_file(path)
        self.source = None

    def __enter__(self):
        self.source = self.path.open(encoding="utf-8")
        self.index = -1
        self.row = None
        return self

    def __exit__(self, *_):
        self.source.close()

    def preprocess(self, frame):
        return frame.index

    def detect(self, position):
        while self.index < position:
            line = self.source.readline(131_073)
            if not line:
                return []
            if len(line) > 131_072:
                raise ValueError("Oversized JSONL detection row")
            row = json.loads(line)
            index = row["frame_index"]
            if type(index) is not int or index <= self.index:
                raise ValueError("Detection frame indices must increase")
            self.index, self.row = index, row
        return [Detection(tuple(d["box"]), d["score"], tuple(d.get("class_scores", {}).items()))
                for d in self.row["detections"]] if self.index == position else []
