"""Generic image-quality research contracts and split isolation."""
import numpy as np
import pytest
from scipy.special import expit

from video_tracking.tracker import Detection
from visual_quality.artifacts import canonical_bytes, load_frozen, save_json
from visual_quality.calibration import calibrate, fit_calibration, isotonic
from visual_quality.dataset import LEVELS, conditions, degrade, verify_isolation
from visual_quality.features import GROUPS, quality_features
from visual_quality.inference import annotate
from visual_quality.matching import match
from visual_quality.metrics import probability_metrics
from visual_quality.models import (Samples, binary_loss, fit_logistic, fit_mlp, make_mlp,
                                   predict_logits, standardize, train_models)
from visual_quality.selective import risk_coverage


def test_sharpness_and_exposure():
    raster = np.tile(np.array([0, 0, 255, 255, 0], dtype=np.uint8), (5, 1))
    global_quality, _ = quality_features(raster, [])
    assert global_quality["image_laplacian_var"] == pytest.approx(1.36)
    assert global_quality["image_gradient_mean"] == pytest.approx(.3)
    assert global_quality["image_tenengrad"] == pytest.approx(.15)
    assert global_quality["image_gradient_anisotropy"] == pytest.approx(1.)
    assert global_quality["image_luma_mean"] == pytest.approx(.4)
    assert global_quality["image_luma_std"] == pytest.approx(np.sqrt(.24))
    assert global_quality["image_dark_fraction"] == pytest.approx(.6)
    assert global_quality["image_bright_fraction"] == pytest.approx(.4)
    assert global_quality["image_p90_p10"] == pytest.approx(1.)
    assert global_quality["image_local_contrast"] > 0


@pytest.mark.parametrize("raster", [np.empty((0, 5)), np.zeros((5,)), np.zeros((5, 5, 4)),
                                  np.full((5, 5), np.nan), np.full((5, 5), 1.1),
                                  np.zeros((5, 5), dtype=np.int32)])
def test_invalid_rasters(raster):
    with pytest.raises(ValueError):
        quality_features(raster, [])


@pytest.mark.parametrize("shape", [(1, 1), (2, 4), (2, 3, 1), (8, 14, 3)])
def test_constant_and_tiny_crops(shape):
    raster = np.full(shape, .5, dtype=np.float32)
    features, rows = quality_features(raster, [Detection((0, 0, 1, 1)), Detection((25, 25, 30, 30))])
    assert features["image_laplacian_var"] == features["image_tenengrad"] == 0
    assert features["image_luma_std"] == features["image_p90_p10"] == 0
    assert features["image_width"] == shape[1]
    assert features["image_height"] == shape[0]
    assert rows[0]["crop_width"] == rows[0]["crop_height"] == 1
    assert rows[0]["box_fraction"] == pytest.approx(1/(shape[0]*shape[1]))
    assert rows[0]["boundary_touch"] == 1
    assert rows[1]["box_fraction"] == rows[1]["crop_width"] == 0
    assert (features, rows) == quality_features(raster, [Detection((0, 0, 1, 1)), Detection((25, 25, 30, 30))])


@pytest.mark.parametrize("kind", LEVELS)
def test_degradation_reproduction(kind):
    image = np.random.default_rng(5).integers(0, 256, size=(30, 35, 3), dtype=np.uint8)
    before = image.copy()
    a, first = degrade(image, kind, 2, 1)
    b, second = degrade(image, kind, 2, 1)
    assert first == second
    assert a.shape == image.shape and np.array_equal(a, b)
    assert np.array_equal(image, before)
    assert not np.array_equal(image, a)


def test_source_split_isolation():
    train = {"source": 1, "sha256": "one", "split": "train"}
    verify_isolation([train, train, {"source": 2, "split": "test"}])
    for other in ({"source": 1, "split": "test"}, {"source": 3, "sha256": "one", "split": "calibration"}):
        with pytest.raises(ValueError):
            verify_isolation([train, other])
    assert len(list(conditions("train"))) == 17
    assert len(list(conditions("test"))) == 28


def test_frozen_one_to_one_matching():
    box = (0, 0, 10, 10)
    emissions = [Detection(box, .95, (("dog", .95),)),
                 Detection(box, .8, (("cat", .8),)),
                 Detection(box, .8, (("cat", .8),))]
    truth = [{"id": 7, "class": "cat", "box": box}, {"id": 2, "class": "cat", "box": box},
             {"id": 12, "class": "car", "box": (20, 20, 30, 30)}]
    labels, missed = match(emissions, truth)
    assert [row["correct"] for row in labels] == [0, 1, 1]
    assert [row["annotation_id"] for row in labels] == [None, 2, 7]
    assert [row["localized_class_correct"] for row in labels] == [0, 1, None]
    assert missed == [12]
    assert match([], truth)[1] == [2, 7, 12]
    assert match(emissions, [])[0][0]["best_iou"] == 0
    at_threshold, _ = match([Detection((0, 0, 5, 10), .9, (("cat", .9),))], [truth[0]])
    assert at_threshold[0]["correct"] == 1


def test_standardization_logistic_loss_and_bounds():
    x = np.array([[1, 5], [2, 5], [4, 5], [5, 5]], dtype=float)
    mean, scale = standardize(x)
    z = (x-mean)/scale
    assert list(mean) == [3, 5]
    assert scale[1] == 1
    assert z[:, 0].std() == pytest.approx(1)
    labels = np.array([0, 0, 1, 1])
    theta = fit_logistic(z, labels, .01)
    logits = z @ theta[:-1] + theta[-1]
    assert np.array_equal(logits > 0, labels)
    assert binary_loss(logits, labels) < np.log(2)
    assert binary_loss(np.zeros(4), labels) == pytest.approx(np.log(2))
    assert all(0 <= value <= 1 for value in expit(logits))


def _sample(split, source):
    return Samples(split, (source,)*4, tuple({"confidence": p} for p in (.1, .2, .8, .9)), (0, 0, 1, 1))


def test_calibration_isolated_and_bounded():
    train, dev, cal = _sample("train", 1), _sample("development", 2), _sample("calibration", 3)
    model = {"type": "raw", "features": ["confidence"]}
    for wrong in (train, dev, _sample("test", 4), _sample("calibration", 1)):
        with pytest.raises(ValueError):
            fit_calibration(model, wrong, train, dev)
    maps = fit_calibration(model, cal, train, dev)
    assert set(maps) == {"platt"}
    assert np.all(np.diff(calibrate(maps["platt"], np.array([-1e3, -1, 1, 1e3]))) >= 0)
    pooled = isotonic(np.array([0, 1, 2, 3]), np.array([0, 1, 0, 1]))
    np.testing.assert_allclose(calibrate(pooled, [-1, 1, 2, 4]), [0, .5, .5, 1])


def test_mlp_forward_loss_and_training_reproduce():
    torch = pytest.importorskip("torch")
    x = np.array([[-1.], [-.8], [.8], [1.]])
    labels = np.array([0, 0, 1, 1])
    assert make_mlp(1, 8)(torch.from_numpy(x).float()).shape == (4, 1)
    best, trace = fit_mlp(x, labels, x, labels, 8)
    assert (best, trace) == fit_mlp(x, labels, x, labels, 8)
    model = {"type": "mlp", "mean": [0.], "scale": [1.], **best}
    assert binary_loss(predict_logits(model, x), labels) == pytest.approx(best["development_loss"], abs=2e-7)
    assert best["development_loss"] < trace[0]["development_loss"]


def test_training_split_validation():
    with pytest.raises(ValueError):
        train_models(_sample("test", 1), _sample("development", 2), GROUPS)
    with pytest.raises(ValueError):
        train_models(_sample("train", 1), _sample("development", 1), GROUPS)


def test_calibration_and_ranking_metrics():
    result = probability_metrics([0., .25, .75, 1.], [0, 0, 1, 1], bins=2, curves=True)
    assert result["brier"] == pytest.approx(.03125)
    assert result["ece"] == pytest.approx(.125)
    assert result["mce"] == pytest.approx(.125)
    assert result["roc_auc"] == result["average_precision"] == 1.
    assert [row["count"] for row in result["bins"]] == [2, 2]
    assert probability_metrics([.4, .4], [0, 1])["roc_auc"] == .5
    with pytest.raises(ValueError):
        probability_metrics([1.2], [1])


def test_tie_aware_coverage():
    result = risk_coverage([.9, .9, .5, .5], [1, 0, 0, 1], targets=(1., .7, .4))
    assert result["coverage"] == [.5, 1.]
    assert result["risk"] == [.5, .5]
    final = result["points"][-1]
    assert final["coverage"] == .5
    assert final["risk"] == final["accepted_accuracy"] == .5
    assert final["correct_rejected"] == final["incorrect_retained"] == 1


def test_safe_reproducible_artifact_and_untouched_emissions(tmp_path):
    raw = {"type": "raw", "features": ["confidence"]}
    data = {"schema": 1, "selected": "raw", "models": {"raw": raw}, "calibration": {}}
    path = tmp_path / "model.json"
    save_json(path, data)
    assert path.read_bytes() == canonical_bytes(dict(reversed(list(data.items()))))
    assert load_frozen(path) == data
    model = load_frozen(path)["models"]["raw"]
    det = Detection((1, 1, 3, 3), .67, (("car", .67), ("dog", .12)))
    detections = [det]
    result = annotate(np.zeros((5, 6, 3), dtype=np.uint8), detections, model)
    assert detections == [det] and detections[0] is det
    assert result["detections"][0]["estimated_correctness"] == .67
    assert result["detections"][0]["quality"]["class_margin"] == pytest.approx(.55)
    with pytest.raises(FileExistsError):
        save_json(path, data)
    with pytest.raises(ValueError):
        load_frozen(tmp_path)



def test_production_entry_points_remain_independent(monkeypatch):
    import subprocess
    import sys

    import video_tracking.__main__ as cli

    subprocess.run([sys.executable, "-c",
                    "import sys; from app import app; paths = app.openapi()['paths']; "
                    "assert 'post' in paths['/api/analyze']; "
                    "assert 'post' in paths['/api/image/preview']; "
                    "assert not any(name.startswith('visual_quality') for name in sys.modules)"],
                   check=True)

    def run(video, detector, *, config, interval, **options):
        assert config.mode == "greedy"
        assert interval == 1
        assert options["temporal"] is None and not options["camera"]
        return {"stop_reason": "eof"}

    monkeypatch.setattr(cli, "process_video", run)
    monkeypatch.setattr(sys, "argv", ["video_tracking", "unused.avi", "--detector", "green-components"])
    assert cli.main() == 0
