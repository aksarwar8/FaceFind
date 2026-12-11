"""Deterministic unit checks and opt-in integration with pinned research assets."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.evaluation.phase4_classes import classification_metrics
from scripts.evaluation.phase4_motion_fixtures import SHAPE, texture
from scripts.evaluation.phase4_trackeval import metrics_from_checkout, official_summary, sequence_data
from scripts.evaluation.phase3_metrics import SequenceMetrics
from video_tracking.bytetrack import ByteTrack, inclusive_iou
from video_tracking.detector import JsonlDetections
from video_tracking.motion import CameraMotion, estimate_similarity
from video_tracking.neural import COCO, NanoDet, STRIDES
from video_tracking.runner import process_video
from video_tracking.temporal import TemporalClasses, TemporalConfig
from video_tracking.tracker import Detection, TrackOutput, Tracker, TrackerConfig
from video_tracking.video import VideoLimits


@pytest.fixture
def neural(tmp_path):
    class Graph:
        def __init__(self):
            self.calls = 0
            self.heads = []
            for stride in STRIDES:
                count = (416 // stride)**2
                self.heads.extend((np.zeros((1, count, 80), np.float32), np.zeros((1, count, 32), np.float32)))
            scores = self.heads[0][0]
            scores[52*24+26, COCO.index("car")] = .35
            scores[52*24+26, COCO.index("truck")] = .20
            scores[52*24+36, COCO.index("person")] = .95
            scores[52*24+10, COCO.index("car")] = .08
            scores[52*24+27, COCO.index("truck")] = .30

        def getUnconnectedOutLayersNames(self):
            return tuple(range(len(self.heads)))

        def setInput(self, blob):
            assert blob.shape == (1, 3, 416, 416)

        def forward(self, outputs):
            self.calls += 1
            return [self.heads[index] for index in reversed(outputs)]

    checkpoint = tmp_path / "test.onnx"
    checkpoint.touch()
    graph = Graph()
    initializations = []

    def load(path):
        initializations.append(path)
        return graph

    model = NanoDet(checkpoint, classes=("car", "truck"), session_factory=load)
    return model, graph, initializations


def test_letterbox_tensor_and_inverse(neural):
    model, _, _ = neural
    frame = SimpleNamespace(image=np.full((101, 201, 3), (10, 40, 200), np.uint8))
    blob, mapping = model.preprocess(frame)
    assert blob.dtype == np.float32 and blob.flags.c_contiguous
    np.testing.assert_allclose(blob[0, :, 200, 200],
                               ((10-103.53)/57.375, (40-116.28)/57.12, (200-123.675)/58.395))
    assert mapping.top == 103 and mapping.left == 0
    np.testing.assert_allclose(mapping.reverse([[-7, 102, 416, 313]]), [[0, 0, 201, 101]])


def test_nanodet_nms_classes_low_confidence_and_session(neural):
    model, graph, initializations = neural
    frame = SimpleNamespace(image=np.zeros((208, 416, 3), np.uint8))
    prepared = model.preprocess(frame)
    for _ in range(2):
        result = model.detect(prepared)
        assert len(result) == 1
        assert result[0].score == pytest.approx(.35)
        assert dict(result[0].class_scores) == pytest.approx({"car": .35, "truck": .20})
        assert result[0].box == pytest.approx((183.5, 63.5, 239.5, 119.5))
    assert len(initializations) == 1 and graph.calls == 2
    assert set(model.last_timings_ms) == {"inference", "postprocess"}
    model.confidence = .40
    assert model.detect(prepared) == []


@pytest.mark.parametrize("angle,shift", [(0, (19, 0)), (0, (0, -11)), (7, (0, 0))])
def test_camera_similarity(angle, shift):
    gray = texture(np.random.default_rng(37))
    matrix = cv2.getRotationMatrix2D((180, 108), angle, 1.)
    matrix[:, 2] += shift
    after = cv2.warpAffine(gray, matrix, (360, 216), borderValue=45)
    estimator = CameraMotion()
    assert estimator.step(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)).reason == "first_frame"
    result = estimator.step(cv2.cvtColor(after, cv2.COLOR_GRAY2BGR))
    assert result.reason == "applied"
    reference = np.array([100, 100, 1])
    assert result.matrix @ reference == pytest.approx(matrix @ reference, abs=1.)


def test_camera_rejects_implausible_transform_and_features():
    rng = np.random.default_rng(9)
    xy = rng.uniform((20, 20), (330, 190), size=(30, 2)).astype(np.float32)
    assert estimate_similarity(xy[:3], xy[:3], SHAPE).reason == "insufficient_matches"
    assert estimate_similarity(xy, xy+500, SHAPE).reason == "implausible_or_local_transform"
    motion = CameraMotion()
    motion.step(np.zeros((216, 360, 3), np.uint8))
    assert motion.step(np.zeros((216, 360, 3), np.uint8)).matrix is None


def test_cut_fallback_and_new_background_reference():
    motion = CameraMotion()
    first, cut = [cv2.cvtColor(texture(np.random.default_rng(seed)), cv2.COLOR_GRAY2BGR)
                  for seed in (44, 65)]
    motion.step(first)
    fallback = motion.step(cut)
    assert fallback.matrix is None
    assert motion.step(cut).reason == "applied"
    trackers = [Tracker(TrackerConfig(mode="sort", minimum_hits=1)) for _ in range(2)]
    box = Detection((5, 10, 25, 30))
    for tracker in trackers:
        tracker.step(0, [box])
    assert trackers[0].step(.04, []) == trackers[1].step(.04, [], camera_transform=fallback.matrix)


def test_compensation_precedes_assignment():
    tracker = Tracker(TrackerConfig(mode="sort", minimum_hits=1))
    first = tracker.step(0, [Detection((10, 20, 40, 40))])[0]
    transform = np.array([[1., 0., 50.], [0., 1., -10.]])
    second = tracker.step(.04, [Detection((60, 10, 90, 30))], camera_transform=transform)
    assert len(second) == 1 and second[0].track_id == first.track_id and second[0].observed


def evidence(car, truck, confidence=1.):
    box = (1, 1, 20, 20)
    return TrackOutput(1, box, True, "confirmed", None, Detection(box, confidence, (("car", car), ("truck", truck))))


@pytest.mark.parametrize(("method", "label", "score"), [
    ("latest", "truck", .9), ("majority", "car", 2/3),
    ("ema", "truck", (.9+.4*.5+.3*.25)/1.75),
    ("weighted", "car", (0.8+0.7+0.2*.1)/2.1),
])
def test_temporal_policies(method, label, score):
    temporal = TemporalClasses(TemporalConfig(method, 3, .5))
    for row in (evidence(.8, .3), evidence(.7, .4), evidence(.2, .9, .1)):
        result = temporal.step([row], {1})[0]
    assert result.category == label and result.category_score == pytest.approx(score)


def test_missing_observations_uncertain_bounded_and_expired():
    temporal = TemporalClasses(TemporalConfig("weighted", 3, minimum=2, threshold=.7))
    assert temporal.step([evidence(.9, .5)], {1})[0].category is None
    predicted = TrackOutput(1, (1, 1, 20, 20), False, "lost", None, evidence(.99, 0).detection)
    assert temporal.step([predicted], {1})[0].category is None
    assert len(temporal.history[1]) == 1
    assert temporal.step([evidence(.5, .6)], {1})[0].category == "car"
    for _ in range(20):
        result = temporal.step([evidence(.5, .6)], {1})[0]
    assert result.category is None and result.category_score == pytest.approx(.6)
    assert len(temporal.history[1]) == 3
    temporal.step([], set())
    assert not temporal.history
    assert temporal.step([evidence(.9, .5)], {1})[0].category is None


def test_precomputed_scores_and_existing_cli(tmp_path):
    path = tmp_path / "boxes.jsonl"
    path.write_text('{"frame_index":0,"detections":[{"box":[1,1,2,2],"score":0.3,"class_scores":{"car":0.3}}]}\n',
                    encoding="utf-8")
    with JsonlDetections(path) as detector:
        assert detector.detect(0)[0].class_scores == (("car", .3),)
        assert not detector.detect(1)
    help_text = subprocess.check_output([sys.executable, "-m", "video_tracking", "--help"], text=True)
    assert "green-components,jsonl,nanodet" in help_text and "--interval" in help_text


def test_inclusive_reference_iou():
    assert inclusive_iou([(0, 0, 2, 2)], [(2, 0, 4, 2)])[0, 0] == pytest.approx(.2)


def test_image_api_routes_and_video_runtime_remain_separate():
    statement = (
        "import sys; from app import app; paths = app.openapi()['paths']; "
        "assert 'post' in paths['/api/analyze']; assert 'post' in paths['/api/image/preview']; "
        "assert 'get' in paths['/api/health']; "
        "assert not any('/video' in path for path in paths); "
        "assert all(not name.startswith('video_tracking') for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", statement], check=True)


def test_temporal_metrics_penalize_stable_wrong():
    result = classification_metrics([("car", ["truck"]*10), ("truck", ["truck"]*10)])
    assert result["frame_accuracy"] == .5 and result["macro_f1"] == pytest.approx(1/3)
    assert result["changes_per_second"] == 0
    assert result["never_stable_rate"] == .5 and result["wrong_persistence_seconds"] == .4


@pytest.mark.skipif(not os.environ.get("FACEFIND_PHASE4_ASSETS"), reason="optional verified Phase 4 research assets")
def test_real_neural_schedule_bytetrack_and_official_metrics():
    assets = Path(os.environ["FACEFIND_PHASE4_ASSETS"])
    model = NanoDet(assets / "nanodet.onnx")
    result = process_video(assets / "rush.webm", model, interval=3, limits=VideoLimits(max_frames=7))
    assert result["frames"] == 7 and result["detector_calls"] == 3
    assert result["core_timing_ms"]["inference"] > 0 and result["detector_initialization_ms"] > 0
    config = TrackerConfig()
    for _ in range(2):
        tracker = ByteTrack(config, 25)
        assert tracker.step(0, [Detection((0, 0, 40, 30), .95)])[0].track_id == 1
        assert tracker.step(.04, [Detection((0, 0, 40, 30), .24)])[0].track_id == 1
        assert tracker.step(.08, None) == []
    assert ByteTrack(config, 25).step(0, [Detection((0, 0, 40, 30), .24)]) == []
    metric = metrics_from_checkout(assets / "TrackEval")
    box = (0, 0, 15, 15)
    truth = [{0: box}]*4
    perfect = official_summary(metric, [sequence_data(truth, truth)])
    assert perfect == dict(HOTA=1, DetA=1, AssA=1, LocA=1, MOTA=1, IDSW=0, Frag=0, IDF1=1)
    changed = official_summary(metric, [sequence_data(truth, [{8: box}, {}, {9: box}, {9: box}])])
    assert changed == pytest.approx(dict(HOTA=np.sqrt(5)/4, DetA=.75, AssA=5/12, LocA=1,
                                         MOTA=.5, IDSW=1, Frag=0, IDF1=4/7))
    gap_with_false_positive = [{8: box}, {10: (30, 30, 45, 45)}, {9: box}, {9: box}]
    assert official_summary(metric, [sequence_data(truth, gap_with_false_positive)])["Frag"] == 1
    legacy = SequenceMetrics()
    for actual, predicted in zip(truth, [{8: box}, {}, {9: box}, {9: box}], strict=True):
        legacy.frame(actual, [TrackOutput(key, xyxy, True, "confirmed", None)
                              for key, xyxy in predicted.items()], [])
    assert legacy.totals()["fragmentations"] == 1
