"""Small numerical fixtures for opt-in postprocessing and preserved defaults."""
import subprocess
import sys

import numpy as np
import pytest

from object_postprocessing.assignment import assign_objects, solve
from object_postprocessing.evaluation import evaluate_image, official_subset, summarize
from object_postprocessing.suppression import Config, suppress
from scripts.evaluation.phase6_data import check_disjoint
from scripts.evaluation.phase6_geometry import counterexamples
from scripts.evaluation.phase6_study import emissions
from video_tracking.association import iou_matrix
from visual_quality.models import as_logits
from visual_quality.calibration import calibrate


BOXES = [[0, 0, 10, 10], [0, 0, 10, 10], [14, 14, 24, 24]]


def test_iou_identical_overlapping_and_disjoint():
    assert iou_matrix(BOXES, [[0, 0, 10, 10], [5, 0, 15, 10]]).tolist() == [
        [1, 1/3], [1, 1/3], [0, 0],
    ]


@pytest.mark.parametrize("box", [[0,0,0,1], [2,0,1,2], [0,0,1,np.nan], [0,0,1]])
def test_invalid_geometry(box):
    with pytest.raises(ValueError):
        suppress([box], [.8], ["cat"])
    with pytest.raises(ValueError):
        assign_objects([{"box": box, "class": "cat", "score": .8}], [])


@pytest.mark.parametrize("method", ["native", "hard", "linear", "gaussian", "diou"])
def test_empty(method):
    result = suppress([], [], [], Config(method))
    assert result.indices.size == result.scores.size == 0


def test_hard_nms_ties_and_raw_scores():
    scores = np.array([.8, .8, .7])
    assert suppress(BOXES, scores, ["car"]*3).indices.tolist() == [0, 2]
    assert scores.tolist() == [.8, .8, .7]


@pytest.mark.parametrize("method", ["hard", "linear", "gaussian", "diou"])
def test_class_aware_identical_box_different_classes(method):
    result = suppress(BOXES, [.8, .8, .7], ["car", "truck", "car"], Config(method))
    assert result.indices.tolist() == [0, 1, 2]
    assert result.scores.tolist() == [.8, .8, .7]


def test_native_agnostic_retains_legacy_behavior():
    assert suppress(BOXES, [.8, .8, .7], ["car", "truck", "car"], Config("native")).indices.tolist() == [0, 2]


def test_linear_and_gaussian_decay():
    boxes = [[0, 0, 10, 10], [2, 0, 12, 10], [14, 14, 24, 24]]
    linear = suppress(boxes, [.9, .8, .5], ["car"]*3, Config("linear"))
    gaussian = suppress(boxes, [.9, .8, .5], ["car"]*3, Config("gaussian"))
    assert linear.indices.tolist() == gaussian.indices.tolist() == [0, 2, 1]
    assert linear.scores.tolist() == pytest.approx([.9, .5, .8/3])
    assert gaussian.scores.tolist() == pytest.approx([.9, .5, .8*np.exp(-(2/3)**2/.5)])


def test_diou_accounts_for_centers():
    boxes = [[0, 0, 10, 10], [2, 0, 12, 10]]
    assert suppress(boxes, [.8, .7], [1,1], Config("hard", overlap=.66)).indices.tolist() == [0]
    assert suppress(boxes, [.8, .7], [1,1], Config("diou", overlap=.66)).indices.tolist() == [0, 1]


def test_threshold_and_calibration_monotonicity():
    boxes = np.asarray(BOXES)
    scores = np.array([.50, .499, .7])
    names = np.array(["car", "truck", "car"])
    config = Config("hard", floor=.50)
    calibration = {"type": "platt", "weights": [.9, -1.]}
    raw = emissions(boxes, scores, names, config)
    calibrated = emissions(boxes, scores, names, config, mapping=calibration)
    assert [row["candidate"] for row in raw] == [row["candidate"] for row in calibrated] == [2,0]
    p = calibrate(calibration, as_logits(scores))
    assert np.array_equal(scores >= .50, p >= calibrate(calibration, as_logits(.50)))


def test_resource_limits():
    with pytest.raises(ValueError):
        suppress(BOXES, [.8]*3, [1]*3, Config(input_limit=2))
    assert suppress(BOXES, [.8]*3, [1]*3, Config(capacity=1)).indices.tolist() == [0]
    with pytest.raises(ValueError):
        solve(np.zeros((501,1)), np.zeros(501), np.ones((501,1)))


def test_assignment_counterexample_and_rectangular_ties():
    data = counterexamples()
    case = data["competition"]["methods"]
    assert case["confidence"]["pairs"] == case["iou"]["pairs"] == [(0,0)]
    assert case["gated"]["pairs"] == [(0,1),(1,0)]
    assert case["gated"]["summed_iou"] == pytest.approx(7/13 + 2/3)
    ambiguous = data["ambiguous"]["methods"]["gated"]
    assert ambiguous["pairs"] == [(0,0),(1,1)]
    assert ambiguous["unmatched_targets"] == [2]
    assert ambiguous["matrix_shape"] == (2,5)


def test_class_gate_and_unmatched():
    data = counterexamples()
    case = data["class_veto"]["methods"]
    assert case["hungarian"]["pairs"] == []
    assert case["gated"]["pairs"] == []
    assert case["gated"]["unmatched_predictions"] == case["gated"]["unmatched_targets"] == [0,1]
    swap = data["partial_class_veto"]["methods"]
    assert swap["gated"]["pairs"] == [(0,1),(1,0)]
    assert swap["hungarian"]["pairs"] == []
    assert data["no_valid"]["methods"]["gated"]["unmatched_predictions"] == [0,1]
    assert data["no_predictions"]["methods"]["gated"]["unmatched_targets"] == [0]


def test_prior_and_cross_split_duplicate_isolation():
    prior = [{"source": 1, "sha256": "x", "phash": 0, "split": "test"}]
    clean = {"source": 2, "sha256": "y", "phash": 65535, "split": "development"}
    check_disjoint(prior, [clean])
    for update in ({"source": 1}, {"sha256": "x"}, {"phash": 31}):
        with pytest.raises(ValueError):
            check_disjoint(prior, [{**clean, **update}])
    with pytest.raises(ValueError):
        check_disjoint(prior, [clean, {**clean, "source": 3, "split": "test"}])


def test_evaluation_duplicate_and_official_coco():
    pytest.importorskip("pycocotools")
    obj = {"id": 1, "class": "car", "box": [0, 0, 10, 10],
           "coco": {"id": 1, "image_id": 1, "category_id": 3, "bbox": [0,0,10,10], "area": 100, "iscrowd": 0}}
    predictions = [{"box": obj["box"], "class": "car", "score": score} for score in (.9,.8)]
    row = evaluate_image(predictions, [obj], {"1": ["small"]})
    assert summarize([row])["duplicate_fraction"] == .5
    source = {"source": 1, "width": 20, "height": 20, "truth": [obj]}
    result = official_subset([row], [source], [{"id": 3, "name": "car"}])
    assert result["ap50"] == pytest.approx(1)
    assert result["ap50_95"] == pytest.approx(1)


def test_existing_entry_points(monkeypatch):
    import video_tracking.__main__ as cli

    subprocess.run([sys.executable, "-c", "import sys; from app import app; "
                    "assert 'post' in app.openapi()['paths']['/api/analyze']; "
                    "assert not any(k.startswith('object_postprocessing') for k in sys.modules)"], check=True)

    def process(video, detector, *, config, interval, **kwargs):
        assert config.mode == "greedy" and interval == 1
        assert kwargs["tracker_factory"] is None and not kwargs["camera"]
        return {"stop_reason": "eof"}

    monkeypatch.setattr(cli, "process_video", process)
    monkeypatch.setattr(sys, "argv", ["video_tracking", "unused.avi", "--detector", "green-components"])
    assert cli.main() == 0
