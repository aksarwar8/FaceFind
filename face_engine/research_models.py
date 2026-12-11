"""Offline local demo adapters for SCRFD KPS and AdaFace IR-18.

This is an experimental application configuration. YuNet/SFace remains the
fallback implementation and its thresholds are unchanged.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from skimage.transform import SimilarityTransform

from face_engine.cpu_settings import AdaFaceCPUSettings, BATCH_SIZES, check_batch_size
from face_engine.detection_strategy import DetectionSettings, run_strategy
from face_engine.timing import span


ROOT = Path(__file__).resolve().parents[1]
SCRFD_MODEL = ROOT / "data/private/models/scrfd_10g_bnkps.onnx"
ADAFACE_MODEL = ROOT / "data/private/models/adaface_ir_18_webface4m_yakhyo.onnx"
SCRFD_SCORE_THRESHOLD = 0.5
SCRFD_NMS_THRESHOLD = 0.4
SCRFD_MAX_DIMENSION = 1280
SCRFD_REFERENCE_RETRY_DIMENSION = 640
# Independently calibrated on 50-way group-photo gallery identities in the
# disjoint end-to-end calibration cohort.
ADAFACE_SIMILARITY_THRESHOLD = 0.26362
ADAFACE_MARGIN_THRESHOLD = 0.07940
ALIGN_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                      [56.0252, 71.7366], [41.5493, 92.3655],
                      [70.7299, 92.2041]], dtype=np.float32)


class StridePaddedSCRFD:
    """Reuse the evaluated SCRFD KPS adapter with stride-32 input padding."""
    def __init__(self, detection_settings=None):
        if not SCRFD_MODEL.is_file():
            raise FileNotFoundError(f"SCRFD checkpoint not found: {SCRFD_MODEL}")
        import sys
        scripts = str(ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from evaluation.compare_widerface_detectors import create_scrfd_adapter
        self.detection_settings = detection_settings or DetectionSettings.from_env()
        self.adapter = create_scrfd_adapter(
            SCRFD_MODEL,
            score_threshold=SCRFD_SCORE_THRESHOLD,
            nms_threshold=SCRFD_NMS_THRESHOLD,
            max_dimension=SCRFD_MAX_DIMENSION,
            dynamic_only=self.detection_settings.kind != "single",
        )

    def detect(self, image):
        settings = getattr(self, "detection_settings", None)
        if settings is None or settings.kind == "single":
            return self._detect_at_scale(image, SCRFD_MAX_DIMENSION)
        return self.detect_profiled(image, settings)[0]

    def detect_profiled(self, image, settings):
        return run_strategy(image, settings,
                            lambda raster: self._detect_at_scale(raster, SCRFD_MAX_DIMENSION),
                            self.adapter.detect)

    def detect_reference(self, image):
        """Retry empty gallery detections at half scale, retaining source coordinates."""
        started = time.perf_counter()
        faces = [face for face in self._detect_at_scale(image, SCRFD_MAX_DIMENSION)
                 if min(face["bbox"][2:]) > 0]
        primary_ms = (time.perf_counter() - started) * 1000
        if faces:
            return faces, {"pass": "primary", "primary_ms": primary_ms, "retry_ms": None}

        started = time.perf_counter()
        retry = self._detect_at_scale(image, SCRFD_REFERENCE_RETRY_DIMENSION)
        faces = [face for face in retry if min(face["bbox"][2:]) > 0]
        return faces, {
            "pass": "retry_640",
            "primary_ms": primary_ms,
            "retry_ms": (time.perf_counter() - started) * 1000,
        }

    def _detect_at_scale(self, image, max_dimension):
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        original_height, original_width = image.shape[:2]
        scale = min(max_dimension / max(original_width, original_height), 1.0)
        with span("detector_resize"):
            if scale < 1.0:
                width, height = int(original_width * scale), int(original_height * scale)
                work = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            else:
                work = image
        with span("detector_padding"):
            height, width = work.shape[:2]
            padded_height = int(math.ceil(height / 32) * 32)
            padded_width = int(math.ceil(width / 32) * 32)
            if (padded_height, padded_width) != (height, width):
                padded = np.zeros((padded_height, padded_width, 3), dtype=work.dtype)
                padded[:height, :width] = work
                work = padded
        rows = self.adapter.detect(work)
        with span("landmark_and_box_mapping"):
            results = []
            for row in rows:
                x1, y1, x2, y2 = map(float, row["bbox"])
                points = np.asarray(row["landmarks"], dtype=np.float32).reshape(5, 2)
                x1, x2 = np.clip(np.array([x1, x2]) / scale, 0, original_width)
                y1, y2 = np.clip(np.array([y1, y2]) / scale, 0, original_height)
                points /= scale
                results.append({
                    "bbox": [float(x1), float(y1), float(max(0, x2 - x1)), float(max(0, y2 - y1))],
                    "landmarks": points.reshape(-1).astype(float).tolist(),
                    "confidence": float(row["confidence"]),
                })
        return results


class AdaFaceEmbedder:
    dimension = 512
    cache_key = "scrfd_adaface_v1"

    def __init__(self, settings=None):
        if not ADAFACE_MODEL.is_file():
            raise FileNotFoundError(f"AdaFace checkpoint not found: {ADAFACE_MODEL}")
        self.settings = settings if settings is not None else AdaFaceCPUSettings.from_env()
        self.session = ort.InferenceSession(
            str(ADAFACE_MODEL), sess_options=self.settings.session_options(ort),
            providers=["CPUExecutionProvider"],
        )
        if self.session.get_providers()[0] != "CPUExecutionProvider":
            raise RuntimeError("AdaFace CPU execution provider was not selected")
        self.input = self.session.get_inputs()[0]
        self.output = self.session.get_outputs()[0]
        if len(self.input.shape) != 4 or self.input.shape[1:] != [3, 112, 112]:
            raise ValueError(f"Unsupported AdaFace input contract: {self.input.shape}")
        if len(self.output.shape) != 2 or self.output.shape[1] != self.dimension:
            raise ValueError(f"Unsupported AdaFace output contract: {self.output.shape}")
        if any(isinstance(shape[0], int) and shape[0] != 1
               for shape in (self.input.shape, self.output.shape)):
            raise ValueError("AdaFace must support singleton inference for reference enrollment")
        self.supports_batch = all(not isinstance(shape[0], int)
                                  for shape in (self.input.shape, self.output.shape))
        self.max_batch_size = self.settings.max_batch_size if self.supports_batch else 1

    @staticmethod
    def align_face(image, detection):
        with span("face_alignment"):
            points = np.asarray(detection["landmarks"], dtype=np.float32).reshape(5, 2)
            transform = SimilarityTransform.from_estimate(points, ALIGN_DST)
            if not transform:
                raise ValueError("AdaFace five-point alignment failed")
            matrix = transform.params[:2, :].astype(np.float32)
            if not np.isfinite(matrix).all():
                raise ValueError("AdaFace alignment produced a non-finite transform")
            return cv2.warpAffine(image, matrix, (112, 112), borderValue=0.0)

    @staticmethod
    def preprocess_crop(crop):
        if crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
            raise ValueError("AdaFace expects a 112x112 uint8 BGR aligned crop")
        return cv2.dnn.blobFromImage(
            crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=False
        )

    @staticmethod
    def normalize(vector):
        with span("embedding_normalization"):
            norm = float(np.linalg.norm(vector))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ValueError("AdaFace returned an invalid embedding")
            return vector / norm

    def _encode_crops(self, crops):
        with span("embedding_preprocessing"):
            blobs = [self.preprocess_crop(crop) for crop in crops]
            batch = blobs[0] if len(blobs) == 1 else np.concatenate(blobs, axis=0)
        with span("embedding_inference"):
            vectors = self.session.run([self.output.name], {self.input.name: batch})[0]
            vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(crops), self.dimension):
            raise RuntimeError(f"AdaFace returned unexpected batch shape: {vectors.shape}")
        return vectors

    def _chunk_sizes(self, count, limit):
        # Use only the power-of-two sizes validated for the repository export.
        supported = tuple(size for size in BATCH_SIZES if size <= limit)
        while count:
            size = next(size for size in reversed(supported) if size <= count)
            yield size
            count -= size

    def get_embeddings(self, crops, *, batch_size=None):
        """Encode aligned crops in input order, propagating unexpected model errors."""
        limit = self.max_batch_size if batch_size is None else min(check_batch_size(batch_size), self.max_batch_size)
        embeddings = np.empty((len(crops), self.dimension), dtype=np.float32)
        start = 0
        for size in self._chunk_sizes(len(crops), limit):
            for index, vector in enumerate(self._encode_crops(crops[start:start + size]), start):
                embeddings[index] = self.normalize(vector)
            start += size
        return embeddings

    def get_embedding(self, image, detection):
        began = time.perf_counter()
        aligned = self.align_face(image, detection)
        after_alignment = time.perf_counter()
        vector = self.normalize(self._encode_crops([aligned])[0])
        self.last_timings_ms = {"alignment": (after_alignment - began) * 1000,
                                "embedding": (time.perf_counter() - after_alignment) * 1000}
        return vector

    def iter_image_embeddings(self, image, detections):
        """Yield ordered vectors or per-face errors without retaining all aligned crops."""
        offset = 0
        for size in self._chunk_sizes(len(detections), self.max_batch_size):
            crops, positions = [], []
            results = [None] * size
            for index, detection in enumerate(detections[offset:offset + size]):
                began = time.perf_counter()
                try:
                    crops.append(self.align_face(image, detection))
                    positions.append((index, (time.perf_counter() - began) * 1000))
                except Exception as error:
                    results[index] = (error, 0.0, 0.0)
            start = 0
            for call_size in self._chunk_sizes(len(crops), self.max_batch_size):
                began = time.perf_counter()
                call_positions = positions[start:start + call_size]
                try:
                    vectors = self._encode_crops(crops[start:start + call_size])
                except Exception as error:
                    # The API reports failures on the affected detections without
                    # silently retrying an unexpected runtime failure as singletons.
                    for index, _ in call_positions:
                        results[index] = (error, 0.0, 0.0)
                else:
                    share = (time.perf_counter() - began) * 1000 / call_size
                    for (index, alignment_ms), vector in zip(call_positions, vectors, strict=True):
                        normalization_started = time.perf_counter()
                        try:
                            outcome = self.normalize(vector)
                        except ValueError as error:
                            outcome = error
                        results[index] = (outcome, alignment_ms,
                                          share + (time.perf_counter() - normalization_started) * 1000)
                start += call_size
            yield from results
            offset += size


class AdaFaceGalleryMatcher:
    """Open-set matcher using the independently calibrated 50-way AdaFace rule."""
    cache_key = "scrfd_adaface_v1"

    def __init__(self):
        self.recognition_threshold = ADAFACE_SIMILARITY_THRESHOLD
        self.margin_threshold = ADAFACE_MARGIN_THRESHOLD

    def match(self, query_embedding, gallery):
        with span("similarity_calculation"):
            names = gallery["names"]
            matrix = np.asarray(gallery["embeddings"], dtype=np.float32)
            query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
            if not names or matrix.shape != (len(names), query.size):
                raise ValueError("Gallery is empty or AdaFace embedding dimensions do not match")
            qnorm = float(np.linalg.norm(query))
            norms = np.linalg.norm(matrix, axis=1)
            if qnorm <= 1e-12 or np.any(norms <= 1e-12):
                raise ValueError("Zero-length AdaFace embedding is invalid")
            scores = np.clip((matrix @ query) / (norms * qnorm), -1.0, 1.0)
        with span("ranking_and_decision"):
            order = np.argsort(scores)[::-1]
            first = int(order[0]); best = float(scores[first])
            second = float(scores[int(order[1])]) if len(order) > 1 else -1.0
            margin = best - second
            accepted = best >= self.recognition_threshold and margin >= self.margin_threshold
        return {
            "identity": names[first] if accepted else None,
            "status": "recognised" if accepted else "unknown",
            "best_score": best, "second_score": second, "margin": float(margin),
            "candidates": [{"name": names[int(i)], "score": float(scores[i])} for i in order[:3]],
        }

    @staticmethod
    def duplicate_status(result):
        return "unknown"
