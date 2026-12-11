from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from face_engine.detection_strategy import (
    DetectionSettings, map_detection, merge_detections, run_strategy, tiles_for,
)
from face_engine.research_models import StridePaddedSCRFD


def row(box, confidence=.93, tag=1):
    return {"bbox": list(box), "landmarks": [float(tag)] * 10, "confidence": confidence}


@pytest.mark.parametrize("shape,tile", [
    ((1300, 770), (640, 640)), ((701, 1400), (640, 480)), ((220, 165), (640, 480)),
])
def test_tiles_cover_right_bottom_and_every_pixel(shape, tile):
    width, height = shape
    grid = tiles_for(width, height, *tile, .25)
    cover = np.zeros((height, width), dtype=bool)
    for x, y, w, h in grid:
        assert (w, h) == (min(width, tile[0]), min(height, tile[1]))
        cover[y:y+h, x:x+w] = True
    assert cover.all()
    assert len(grid) == len(set(grid))
    assert grid[-1][0] + grid[-1][2] == width
    assert grid[-1][1] + grid[-1][3] == height
    if width < tile[0] and height < tile[1]:
        assert grid == [(0, 0, width, height)]


def test_map_padding_roi_and_realized_xy_scales():
    sample = row([12, 24, 52, 54])
    sample["landmarks"] = [12, 24, 52, 54, 32, 39, 22, 45, 42, 45]
    result = map_detection(sample, (100, 300, 80, 120), (40, 90), 12, 24)
    assert result["bbox"] == pytest.approx([100, 300, 80, 40])
    assert result["landmarks"] == pytest.approx([100, 300, 180, 340, 140, 320, 120, 328, 160, 328])
    assert result["confidence"] == sample["confidence"]
    assert map_detection(row([100, 10, 110, 18]), (0, 0, 80, 60), (40, 30)) is None


def test_scaling_and_stride_padding_reuse_detector():
    raster = np.zeros((801, 1440, 3), dtype=np.uint8)
    returned = row([16, 16, 32, 32])
    infer = Mock(return_value=[returned])
    settings = DetectionSettings(kind="multiscale", scales=(640, 1600))
    found, info = run_strategy(raster, settings, Mock(), infer)
    assert [args.args[0].shape for args in infer.call_args_list] == [(384, 640, 3), (896, 1600, 3)]
    assert info["calls"] == 2 and info["pixels"] == 640*384 + 1600*896
    assert [item["provenance"]["long_edge"] for item in found] == [640, 1600]
    assert found[0]["bbox"][0] == pytest.approx(36)
    assert found[1]["bbox"][0] == pytest.approx(14.4)
    assert returned["bbox"] == [16, 16, 32, 32]


def test_cross_tile_keeps_winner_landmarks_and_nearby_face():
    first = row([472, 30, 37, 38], confidence=.94, tag=1)
    duplicate = row([471, 30, 38, 38], confidence=.96, tag=2)
    neighbor = row([498, 27, 40, 45], confidence=.91, tag=3)
    won, count = merge_detections([[first], [duplicate, neighbor]], .55)
    assert count == 1
    assert won == [duplicate, neighbor]
    assert won[0]["landmarks"] == [2] * 10
    assert merge_detections([[neighbor, duplicate]], .55)[1] == 0
    assert merge_detections([[], []], .55) == ([], 0)


def test_overlap_duplicate_is_mapped_across_tile_origins():
    raster = np.zeros((480, 1000, 3), dtype=np.uint8)
    infer = Mock(side_effect=[[row([430, 33, 490, 93], .8)], [row([70, 33, 130, 93], .9)]])
    result, info = run_strategy(raster, DetectionSettings(kind="tiled", include_full=False),
                                Mock(side_effect=AssertionError("unexpected full pass")), infer)
    assert len(result) == 1 and info["suppressed"] == 1
    assert result[0]["bbox"] == [430, 33, 60, 60]
    assert result[0]["provenance"]["roi"] == (360, 0, 640, 480)


def test_large_face_fragmentation_and_full_pass_recovery():
    raster = np.zeros((480, 1000, 3), dtype=np.uint8)
    fragments = [[row([150, 40, 640, 420], .81)], [row([0, 40, 540, 420], .82)]]
    whole_face = lambda _: [row([150, 40, 750, 380], .98, tag=9)]
    tiled, _ = run_strategy(raster, DetectionSettings(kind="tiled", include_full=False),
                            whole_face, Mock(side_effect=fragments))
    assert len(tiled) == 2  # The two partial boxes have IoU below .55.
    merged, trace = run_strategy(raster, DetectionSettings(kind="tiled"),
                                 whole_face, Mock(side_effect=fragments))
    assert len(merged) == 1 and trace["suppressed"] == 2
    assert merged[0]["bbox"] == [150, 40, 750, 380]
    assert merged[0]["landmarks"] == [9] * 10


@pytest.mark.parametrize("overrides", [
    {"kind": "new"}, {"scales": (640, 640)}, {"scales": (1920,)}, {"tile_width": 641},
    {"overlap": float("nan")}, {"merge_iou": .98}, {"max_passes": 0}, {"max_work_pixels": 1},
])
def test_invalid_settings(overrides):
    with pytest.raises(ValueError):
        DetectionSettings(**overrides)


def test_resource_budget_fallback_uses_entire_single_pass_without_clipping():
    primary = Mock(return_value=[row([7, 9, 5, 11])])
    infer = Mock(side_effect=AssertionError("the tile plan must be rejected up front"))
    raster = np.zeros((1200, 1300, 3), dtype=np.uint8)
    settings = DetectionSettings(kind="tiled", include_full=False, max_tiles=1)
    rows, trace = run_strategy(raster, settings, primary, infer)
    primary.assert_called_once()
    assert rows[0]["bbox"] == [7, 9, 5, 11]
    assert trace["calls"] == 1 and trace["fallback"] == "budget_single_fallback"
    assert not infer.called
    with pytest.raises(ValueError, match="dimensions"):
        run_strategy(np.zeros((4, 8193, 3), dtype=np.uint8), settings, primary, infer)


def test_adaptive_routes_on_size_and_detected_distribution():
    infer = Mock(return_value=[])
    settings = DetectionSettings(kind="adaptive")
    first = Mock(return_value=[row([80, 100, 120, 250])])
    image = np.zeros((720, 960, 3), dtype=np.uint8)
    assert run_strategy(image, settings, first, infer)[1]["calls"] == 1
    first.return_value = [row([83, 100, 18, 22])]
    assert run_strategy(image, settings, first, infer)[1]["calls"] == 2
    assert infer.call_count == 1


def test_opt_in_groups_do_not_replace_the_legacy_enrollment_retry():
    detector = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    detector.detection_settings = DetectionSettings(kind="tiled")
    detector.adapter = SimpleNamespace(detect=Mock(side_effect=[[], [row([16, 16, 48, 48])]]))
    image = np.zeros((800, 1280, 3), dtype=np.uint8)
    faces, trace = detector.detect_reference(image)
    assert trace["pass"] == "retry_640" and len(faces) == 1
    assert [call.args[0].shape for call in detector.adapter.detect.call_args_list] == [(800, 1280, 3), (416, 640, 3)]


def test_experimental_detection_provenance_does_not_leak_in_analyze():
    import asyncio
    import io
    import cv2
    from starlette.datastructures import UploadFile
    from starlette.requests import Request
    from api.routes import analyze_group_photo
    from face_engine.research_models import AdaFaceGalleryMatcher

    detector = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    detector.detection_settings = DetectionSettings(kind="multiscale", scales=(640, 1280))
    detector.adapter = SimpleNamespace(detect=Mock(return_value=[row([4, 6, 40, 50])]))
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    session = SimpleNamespace(detector=detector, matcher=AdaFaceGalleryMatcher(),
        embedder=SimpleNamespace(get_embedding=lambda *_: np.array([1, 0], dtype=np.float32)),
        gallery={"names": ["reference"], "embeddings": np.array([[1, 0]], dtype=np.float32),
                 "pipeline_id": "scrfd_adaface", "revision": "g"},
        active_pipeline_id="scrfd_adaface")
    request = Request({"type": "http", "app": SimpleNamespace(state=session)})
    payload = cv2.imencode(".jpg", image)[1].tobytes()
    for _ in range(2):
        output = asyncio.run(analyze_group_photo(request, UploadFile(file=io.BytesIO(payload))))
        assert output["summary"]["recognised"] == 1
        assert output["results"][0]["bbox"] == [4, 6, 36, 44]
        assert "provenance" not in output["results"][0]
    assert detector.adapter.detect.call_count == 2
