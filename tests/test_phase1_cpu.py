from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from face_engine.cpu_settings import AdaFaceCPUSettings
from face_engine.pipeline import recognize_image
from face_engine.research_models import AdaFaceEmbedder, AdaFaceGalleryMatcher
from face_engine.timing import capture, span, summarize


class Session:
    def __init__(self, dynamic=True):
        self.axis = "batch" if dynamic else 1
        self.batches = []
        self.error = None

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_inputs(self):
        return [SimpleNamespace(name="in", shape=[self.axis, 3, 112, 112])]

    def get_outputs(self):
        return [SimpleNamespace(name="out", shape=[self.axis, 512])]

    def run(self, outputs, inputs):
        scores = inputs["in"]
        self.batches.append(len(scores))
        if self.error:
            raise self.error
        markers = np.rint(scores[:, 0, 0, 0] * 127.5 + 127.5).astype(int)
        result = np.zeros((len(scores), 512), np.float32)
        result[np.arange(len(scores)), markers] = 21.0
        return [result]


def embedder(monkeypatch, *, dynamic=True, cap=4):
    session = Session(dynamic)
    monkeypatch.setattr("face_engine.research_models.ADAFACE_MODEL",
                        SimpleNamespace(is_file=lambda: True, __str__=lambda: "local"))
    monkeypatch.setattr("face_engine.research_models.ort.InferenceSession", lambda *a, **k: session)
    return AdaFaceEmbedder(AdaFaceCPUSettings(max_batch_size=cap)), session


def crop(marker):
    return np.full((112, 112, 3), marker, dtype=np.uint8)


def test_empty_batch(monkeypatch):
    model, session = embedder(monkeypatch)
    assert model.get_embeddings([]).shape == (0, 512)
    assert session.batches == []


@pytest.mark.parametrize(("markers", "groups"), [([9], [1]), ([5, 4], [2]), ([5, 1, 4, 3, 2, 7, 6], [4, 2, 1])])
def test_batches_preserve_order_and_independent_norm(monkeypatch, markers, groups):
    model, session = embedder(monkeypatch)
    crops = [crop(marker) for marker in markers]
    actual = model.get_embeddings(crops)
    assert session.batches == groups
    assert np.argmax(actual, axis=1).tolist() == markers
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), np.ones(len(markers)), atol=1e-7)
    sequential = model.get_embeddings(crops, batch_size=1)
    np.testing.assert_array_equal(actual, sequential)
    assert model.session is session


def test_static_singleton_is_explicit_sequential_fallback(monkeypatch):
    model, session = embedder(monkeypatch, dynamic=False, cap=32)
    assert not model.supports_batch
    assert model.max_batch_size == 1
    assert np.argmax(model.get_embeddings([crop(2), crop(3)], batch_size=32), axis=1).tolist() == [2, 3]
    assert session.batches == [1, 1]


def test_failed_batch_propagates_without_retry(monkeypatch):
    model, session = embedder(monkeypatch)
    session.error = RuntimeError("test runtime failure")
    with pytest.raises(RuntimeError, match="test runtime failure"):
        model.get_embeddings([crop(2), crop(3)])
    assert session.batches == [2]


def test_group_keeps_order_duplicate_policy_and_failed_alignment(monkeypatch):
    model, session = embedder(monkeypatch)
    def align(_, row):
        if row["index"] == 2:
            raise ValueError("landmarks")
        return crop(row["index"])
    monkeypatch.setattr(model, "align_face", align)
    rows = [{"index": index, "bbox": [i, 0, 1, 1], "confidence": 1}
            for i, index in enumerate([3, 2, 3, 9, 4])]
    detector = SimpleNamespace(detect=lambda _: rows)
    gallery = {"names": ["three", "nine"], "embeddings": np.eye(512, dtype=np.float32)[[3, 9]]}
    matcher = AdaFaceGalleryMatcher()
    image = np.zeros((8, 8, 3), np.uint8)
    batched = recognize_image(image, gallery, detector, model, matcher)
    assert session.batches == [2, 1, 1]
    model.max_batch_size = 1
    sequential = recognize_image(image, gallery, detector, model, matcher)
    assert batched["results"] == sequential["results"]
    assert [row["status"] for row in batched["results"]] == [
        "recognised", "error", "unknown", "recognised", "unknown"]
    assert batched["results"][2]["conflict_with"] == 1


@pytest.mark.parametrize("settings", [
    {"FACEFIND_ADAFACE_MAX_BATCH": "0"},
    {"FACEFIND_ADAFACE_MAX_BATCH": "yes"},
    {"FACEFIND_ADAFACE_ORT_MODE": "threads"},
    {"FACEFIND_ADAFACE_ORT_GRAPH": "everything"},
    {"FACEFIND_ADAFACE_ORT_INTRA": "99999"},
    {"FACEFIND_ADAFACE_ORT_INTER": "2"},
])
def test_invalid_cpu_configuration(settings):
    with pytest.raises(ValueError):
        AdaFaceCPUSettings.from_env(settings)


def test_settings_session_creation(monkeypatch):
    import onnxruntime as ort
    monkeypatch.setattr("face_engine.cpu_settings.os.cpu_count", lambda: 8)
    opts = AdaFaceCPUSettings.from_env({
        "FACEFIND_ADAFACE_MAX_BATCH": "3", "FACEFIND_ADAFACE_ORT_INTRA": "2",
        "FACEFIND_ADAFACE_ORT_INTER": "2", "FACEFIND_ADAFACE_ORT_MODE": "parallel",
        "FACEFIND_ADAFACE_ORT_GRAPH": "extended",
    }).session_options(ort)
    assert opts.intra_op_num_threads == opts.inter_op_num_threads == 2
    assert opts.execution_mode == ort.ExecutionMode.ORT_PARALLEL
    assert opts.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED


def test_spans_are_exclusive_and_request_local():
    def measure(name):
        with capture() as records, span("request"):
            with span(name):
                with span("model"):
                    pass
            with span(name):
                pass
        result = summarize(records)
        assert result[name]["calls"] == 2
        assert all(row["exclusive_ms"] >= 0 for row in result.values())
        assert result["request"]["inclusive_ms"] == pytest.approx(sum(r["exclusive_ms"] for r in result.values()))
        return result
    with ThreadPoolExecutor(max_workers=2) as workers:
        profiles = list(workers.map(measure, ["first", "second"]))
    assert "second" not in profiles[0] and "first" not in profiles[1]


def test_api_benchmark_converts_xywh_before_iou_assignment():
    from scripts.evaluation.benchmark_phase1_api import group_outcome

    truth = [{"identity": "person", "known": True, "bbox": [50, 80, 65, 100]}]
    response = {"results": [{"identity": "reference-00", "status": "recognised",
                             "confidence": .9, "bbox": [50, 80, 15, 20]}]}
    counts = group_outcome(response, truth, {"person": "reference-00"})
    assert counts["tp"] == counts["correct_known"] == 1
    assert counts["fp"] == counts["fn"] == 0
