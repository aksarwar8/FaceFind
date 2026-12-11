"""Hand-computed cases for the Phase 7 inference and scoring boundaries."""
from collections import Counter

import numpy as np
import pytest

from scripts.evaluation.phase7_data import window
from scripts.evaluation.phase7_metrics import (bootstrap_weights, common_risk, detection_deltas,
                                               detection_summary, outcome)
from scripts.evaluation.phase7_publish import check_cache_rows
from scripts.evaluation.phase7_study import parse_sensor
from scripts.evaluation.phase7_tracking import resampled_tracking


def test_window_centering_and_short_recordings():
    assert list(window(0, 100)) == list(range(20, 80))
    assert list(window(10, 13)) == [10, 11, 12, 13]


def test_detection_scoring_prioritizes_car_over_ignore_and_preserves_duplicates():
    truth = [
        {"id": 1, "category": "Car", "box": (0, 0, 10, 10), "occlusion": 2, "truncation": 1},
        {"id": 2, "category": "Car", "box": (20, 0, 30, 10), "occlusion": 0, "truncation": 0},
        {"id": 3, "category": "Van", "box": (40, 0, 50, 10), "occlusion": 0, "truncation": 0},
        {"id": -1, "category": "DontCare", "box": (0, 0, 15, 15)},
        {"id": -1, "category": "DontCare", "box": (55, 0, 80, 15)},
    ]
    boxes = np.array([(0, 0, 10, 10), (0, 0, 10, 10), (40, 0, 50, 10),
                      (60, 0, 65, 5), (85, 0, 90, 10)])
    labels, counts = outcome(boxes, [.9, .8, .7, .6, .5], truth)
    assert labels.tolist() == [1, 0, -1, -1, 0]
    metrics = detection_summary(counts)
    assert metrics["counts"]["duplicates"] == 1
    assert metrics["recall"] == .5
    assert metrics["groups"]["occlusion_2"]["recall"] == 1.
    assert metrics["groups"]["crowded"]["recall"] is None


def test_paired_cluster_bootstrap_keeps_undefined_draws_visible():
    base = [Counter(tp=1), Counter()]
    alternative = [Counter(tp=0, fn=1), Counter()]
    weights = np.array([[0, 2], [1, 1], [2, 0]])
    assert detection_deltas(base, alternative, weights)["recall"] == {"valid_draws": 2, "ci": [-1, -1]}
    assert np.array_equal(bootstrap_weights(5), bootstrap_weights(5))
    assert np.all(bootstrap_weights(5).sum(axis=1) == 5)


def test_risk_comparison_retains_whole_score_ties():
    values = np.arange(10)
    assert common_risk(values, np.ones(10), np.ones(10)) is None
    assert common_risk(values, values, np.ones(10)) == {"coverage": .9, "risk_gain": 0.}


def test_tracking_bootstrap_pools_counts_and_uses_sequences_for_switches():
    perfect = {"Identity": {"IDTP": 10, "IDFP": 0, "IDFN": 0},
               "CLEAR": {"CLR_TP": 10, "CLR_FP": 0, "CLR_FN": 0, "IDSW": 0}}
    miss = {"Identity": {"IDTP": 0, "IDFP": 0, "IDFN": 1},
            "CLEAR": {"CLR_TP": 0, "CLR_FP": 0, "CLR_FN": 1, "IDSW": 0}}
    perfect["HOTA"] = {"HOTA_TP": np.array([10]), "HOTA_FP": np.array([0]),
                       "HOTA_FN": np.array([0]), "AssA": np.array([1.])}
    miss["HOTA"] = {"HOTA_TP": np.array([0]), "HOTA_FP": np.array([0]),
                    "HOTA_FN": np.array([1]), "AssA": np.array([0.])}
    stats = resampled_tracking([{"metrics": perfect}, {"metrics": miss}], np.array([[1, 1]]))
    assert stats["IDF1"][0] == 20/21
    assert stats["MOTA"][0] == 10/11
    assert stats["HOTA"][0] == np.sqrt(10/11)


def test_camera_strata_use_external_horizontal_velocity():
    raw = b"0 0 0 0 0 0 0.3 0.4\n0 0 0 0 0 0 2 0\n"
    assert parse_sensor(raw, [0])["motion"] == "stationary"
    assert parse_sensor(raw, [1])["motion"] == "moving"
    assert parse_sensor(raw, [0, 1])["motion"] == "mixed"


def test_fresh_replay_accepts_small_learned_score_drift_only():
    def row(raw, learned):
        return {"index": 0, "variants": {}, "clean": {"boxes": [[0, 0, 4, 4]], "scores": [raw],
                                                      "probabilities": [[raw, .03, learned]]}}
    counts, maximum = check_cache_rows([row(.2, .3)], [row(.2, .3+1e-9)])
    assert counts == 1
    assert maximum == pytest.approx(1e-9)
    with pytest.raises(ValueError, match="geometry, confidence or transform"):
        check_cache_rows([row(.2, .3)], [row(.21, .3)])
    with pytest.raises(ValueError, match="exceeded tolerance"):
        check_cache_rows([row(.2, .3)], [row(.2, .31)])
