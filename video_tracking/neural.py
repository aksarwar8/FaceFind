"""CPU inference for the OpenCV Zoo NanoDet-Plus 416 FP32 export."""
from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np

from .tracker import Detection
from .video import local_file


COCO = tuple(("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,"
              "fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,"
              "elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,"
              "skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,"
              "tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,"
              "orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,"
              "dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,"
              "toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(","))
VEHICLES = ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat")
SIZE = 416
STRIDES = (8, 16, 32)
MEAN = np.array([103.53, 116.28, 123.675], np.float32)
STD = np.array([57.375, 57.12, 58.395], np.float32)


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    def reverse(self, boxes):
        result = np.array(boxes, dtype=np.float64, copy=True)
        result[:, ::2] = np.clip((result[:, ::2] - self.left) * self.width / self.resized_width, 0, self.width)
        result[:, 1::2] = np.clip((result[:, 1::2] - self.top) * self.height / self.resized_height, 0, self.height)
        return result


def _session(path):
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


class NanoDet:
    """Retain absolute sigmoid scores over allowed object categories."""
    def __init__(self, checkpoint, *, confidence=.10, classes=VEHICLES, nms=.60,
                 capacity=128, session_factory=_session):
        classes = frozenset(classes)
        if not classes or not classes <= set(COCO[1:]):
            raise ValueError("Specify a nonempty allowlist of COCO object classes excluding person")
        if not 0 <= confidence <= 1 or not 0 < nms <= 1 or not 1 <= capacity <= 1024:
            raise ValueError("Invalid NanoDet threshold or capacity")
        self.class_ids = [index for index, name in enumerate(COCO) if name in classes]
        self.labels = [COCO[index] for index in self.class_ids]
        self.confidence, self.nms, self.capacity = confidence, nms, capacity
        self.anchors = {}
        for stride in STRIDES:
            axis = np.arange(SIZE // stride) * stride + (stride - 1) / 2
            self.anchors[stride] = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        start = perf_counter_ns()
        self.session = session_factory(local_file(checkpoint))
        self.outputs = self.session.getUnconnectedOutLayersNames()
        self.initialization_ms = (perf_counter_ns() - start) / 1e6
        self.last_timings_ms = {}

    def preprocess(self, frame):
        image = frame.image
        height, width = image.shape[:2]
        scale = SIZE / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (SIZE - w) // 2, (SIZE - h) // 2
        raster = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        raster[top:top+h, left:left+w] = cv2.resize(image, (w, h))
        blob = np.ascontiguousarray(((raster - MEAN) / STD).transpose(2, 0, 1)[None])
        return blob, Letterbox(width, height, w, h, left, top)

    def detect(self, prepared):
        blob, mapping = prepared
        start = perf_counter_ns()
        outputs = self.infer_heads(blob)
        inferred = perf_counter_ns()
        result = self.decode(outputs, mapping)
        self.last_timings_ms = {"inference": (inferred - start) / 1e6,
                                "postprocess": (perf_counter_ns() - inferred) / 1e6}
        return result

    def infer_heads(self, blob):
        """Return the existing session's unmodified output tensors."""
        self.session.setInput(blob)
        return self.session.forward(self.outputs)

    def decode(self, outputs, mapping):
        box, scores = self.decode_candidates(outputs, mapping)
        confidence = scores.max(axis=1)
        xywh = np.column_stack((box[:, :2], box[:, 2:] - box[:, :2]))
        # Class-agnostic suppression avoids duplicate tracks when an object's top category flips.
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), confidence.tolist(), 0., self.nms)
        return [Detection(tuple(box[i]), float(confidence[i]), tuple(zip(self.labels, map(float, scores[i]))))
                for i in np.asarray(keep, dtype=int).ravel()[:self.capacity]]

    def decode_candidates(self, outputs, mapping, *, confidence=None, full_scores=False):
        """Expose the shared pre-NMS decode for explicit offline experiments."""
        floor = self.confidence if confidence is None else confidence
        if not 0 <= floor <= 1:
            raise ValueError("Invalid NanoDet candidate floor")
        heads = {}
        for output in outputs:
            shape = output.shape
            if len(shape) == 3 and shape[0] == 1:
                shape = shape[1:]
                output = output[0]
            if shape in heads:
                raise ValueError("Duplicate NanoDet head shape")
            heads[shape] = output
        boxes, scores = [], []
        for stride, centers in self.anchors.items():
            classification = heads.get((len(centers), len(COCO)))
            regression = heads.get((len(centers), 32))
            if classification is None or regression is None:
                raise ValueError("Unexpected NanoDet-Plus 416 output shapes")
            allowed = classification[:, self.class_ids]
            valid = (np.isfinite(allowed).all(axis=1) & (allowed >= 0).all(axis=1)
                     & (allowed <= 1).all(axis=1) & (allowed.max(axis=1) >= floor)
                     & np.isfinite(regression).all(axis=1))
            logits = regression[valid].reshape(-1, 4, 8)
            distribution = np.exp(logits - logits.max(axis=2, keepdims=True))
            distances = (distribution @ np.arange(8)) / distribution.sum(axis=2) * stride
            points = centers[valid]
            boxes.append(np.column_stack((points - distances[:, :2], points + distances[:, 2:])))
            scores.append((classification if full_scores else allowed)[valid])
        box = mapping.reverse(np.concatenate(boxes))
        scores = np.concatenate(scores)
        valid = (box[:, 2:] > box[:, :2]).all(axis=1)
        return box[valid], scores[valid]
