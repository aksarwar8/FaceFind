"""Bounded OpenCV decoding and optional video annotations."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


def local_file(value):
    path = Path(value)
    if "://" in str(value) or str(path).startswith(("\\\\", "//")):
        raise ValueError("An offline local file is required")
    resolved = path.resolve(strict=True)
    if str(resolved).startswith(("\\\\", "//")) or not resolved.is_file():
        raise ValueError("An offline local file is required")
    return resolved


def local_video(value):
    path = local_file(value)
    with path.open("rb") as handle:
        magic = handle.read(16)
    kind = path.suffix.lower()
    # Keep local playlist and script files out of the media backend, including
    # manifests renamed with a supported video suffix.
    valid = ((kind == ".avi" and magic[:4] == b"RIFF" and magic[8:12] == b"AVI ") or
             (kind in {".mp4", ".mov", ".m4v"} and magic[4:8] == b"ftyp") or
             (kind in {".mkv", ".webm"} and magic.startswith(b"\x1a\x45\xdf\xa3")))
    if not valid:
        raise ValueError("Expected a local AVI, MP4/MOV, Matroska or WebM container")
    return path


@dataclass(frozen=True)
class VideoLimits:
    max_frames: int = 10_000
    max_seconds: float = 300
    max_edge: int = 4096
    max_pixels: int = 8_388_608
    fallback_fps: float = 25
    max_bad_frames: int = 4

    def __post_init__(self):
        values = (self.max_frames, self.max_edge, self.max_pixels, self.max_bad_frames)
        if any(type(v) is not int or v < 1 for v in values):
            raise ValueError("Frame and image limits must be positive integers")
        if not 0 < self.max_seconds <= 86_400 or not .01 <= self.fallback_fps <= 1000:
            raise ValueError("Invalid duration or fallback FPS")


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp: float
    time_source: str
    image: np.ndarray


class VideoReader:
    def __init__(self, path, limits=VideoLimits()):
        self.path = local_video(path)
        self.limits = limits
        self.capture = None

    def __enter__(self):
        self.capture = cv2.VideoCapture(str(self.path), cv2.CAP_ANY)
        if not self.capture.isOpened():
            self.capture.release()
            self.capture = None
            raise ValueError("OpenCV could not open the video file")
        try:
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.source_fps = fps if .01 <= fps <= 1000 else None
            self.effective_fps = self.source_fps or self.limits.fallback_fps
            self.declared_frames = self._count(cv2.CAP_PROP_FRAME_COUNT)
            self.width = self._count(cv2.CAP_PROP_FRAME_WIDTH)
            self.height = self._count(cv2.CAP_PROP_FRAME_HEIGHT)
            if self.width and self.height:
                self._dimensions(self.width, self.height)
            self.index = self.bad = self.bad_streak = 0
            self._clock = self._origin = None
            self.stop_reason = None
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _count(self, prop):
        number = self.capture.get(prop)
        return int(number) if isfinite(number) and number >= 1 else None

    def _dimensions(self, width, height):
        if max(width, height) > self.limits.max_edge or width*height > self.limits.max_pixels:
            raise ValueError("Video frame dimensions exceed configured limits")

    def __iter__(self):
        if self.capture is None:
            raise RuntimeError("Use VideoReader in a context manager")
        while self.index < self.limits.max_frames:
            ok, image = self.capture.read()
            if not ok:
                self.stop_reason = ("early_decode_stop" if self.declared_frames is not None
                                    and self.index < self.declared_frames else "eof")
                return
            i = self.index
            self.index += 1
            raw = self.capture.get(cv2.CAP_PROP_POS_MSEC)/1000
            if isfinite(raw) and raw >= 0 and (self._clock is None or raw > self._clock+1e-9):
                timestamp, source = raw, "decoder"
            else:
                timestamp = 0 if self._clock is None else self._clock+1/self.effective_fps
                source = "fps_fallback"
            self._clock = timestamp
            if self._origin is None:
                self._origin = timestamp
            elapsed = timestamp-self._origin
            if elapsed >= self.limits.max_seconds:
                self.stop_reason = "duration_limit"
                return
            if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                    or image.dtype != np.uint8 or not image.size):
                self.bad += 1
                self.bad_streak += 1
                if self.bad_streak >= self.limits.max_bad_frames:
                    self.stop_reason = "bad_frame_limit"
                    return
                continue
            self._dimensions(image.shape[1], image.shape[0])
            self.bad_streak = 0
            yield Frame(i, elapsed, source, image)
        self.stop_reason = "frame_limit"


class AnnotatedVideo:
    """Stream annotations to a new MJPG file at the source nominal FPS."""
    def __init__(self, target, fps):
        self.target = Path(target).resolve()
        if str(target).startswith(("\\\\", "//")) or str(self.target).startswith(("\\\\", "//")):
            raise ValueError("Annotated video must use a local output path")
        if self.target.suffix.lower() != ".avi":
            raise ValueError("Annotated output must be an AVI file")
        self.fps = fps
        self.writer = self.size = None

    def __enter__(self):
        with self.target.open("xb"):
            pass
        return self

    def __exit__(self, *_):
        if self.writer is not None:
            self.writer.release()
        if self.target.stat().st_size == 0:
            self.target.unlink()

    def write(self, frame, tracks, detector_calls):
        height, width = frame.image.shape[:2]
        if self.writer is None:
            self.size = (width, height)
            self.writer = cv2.VideoWriter(str(self.target), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, self.size)
            if not self.writer.isOpened():
                raise ValueError("OpenCV could not open the annotated video writer")
        if self.size != (width, height):
            raise ValueError("Annotated output requires constant frame dimensions")
        canvas = frame.image.copy()
        for result in tracks:
            x1,y1,x2,y2 = (round(x) for x in result.box)
            color = (80, 235, 80) if result.observed else (40, 150, 255)
            marker = "obs" if result.observed else "pred"
            category = f" {result.category}" if result.category else ""
            if result.category is None and result.category_score is not None:
                category = " uncertain"
            cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
            cv2.putText(canvas,f"{result.track_id} {marker}{category}", (x1,max(12,y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        cv2.putText(canvas,f"frame {frame.index} | tracks {len(tracks)} | detector calls {detector_calls}",
                    (6,16),cv2.FONT_HERSHEY_SIMPLEX,.42,(230,230,230),1,cv2.LINE_AA)
        self.writer.write(canvas)
