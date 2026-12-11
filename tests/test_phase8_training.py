"""Focused generic vision tests with no external image or weight dependency."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from generic_vision.data import CLASSES, candidates, polygon_mask, transform, validate_manifest
from generic_vision.metrics import confusion, summarize
from generic_vision.models import build, segmentation_loss
from generic_vision import train as training


@pytest.fixture(autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_coco_filter_and_polygon_decode():
    polygon = [1, 1, 5, 1, 5, 5, 1, 5]
    source = dict(id=1, width=8, height=8, license=4)
    label = dict(category_id=1, image_id=1, area=16, iscrowd=0, segmentation=[polygon])
    coco = {"categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "person"}],
            "images": [source], "annotations": [label]}
    assert candidates(coco)["car"] == [(source, [label])]
    assert polygon_mask([label], 8, 8).sum() == 16
    coco["annotations"].append({**label, "category_id": 2})
    assert candidates(coco) == {}
    with pytest.raises(ValueError, match="polygons"):
        polygon_mask([{**label, "segmentation": [[0, 1]]}], 8, 8)


def test_manifest_rejects_cross_split_duplicate_and_invalid_label():
    row = dict(id=1, split="train", license=4, label="dog", sha256="a", phash=0, mirrored_phash=0)
    manifest = {"schema": 1, "classes": list(CLASSES), "rows": [row]}
    validate_manifest(manifest)
    manifest["rows"].append({**row, "id": 2, "split": "test", "sha256": "b", "phash": 7})
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(manifest)
    manifest["rows"] = [{**row, "label": "person"}]
    with pytest.raises(ValueError, match="metadata"):
        validate_manifest(manifest)


def test_synchronized_spatial_augmentation_and_validation_transform():
    mask = np.zeros((16, 16), np.uint8)
    mask[2:9, 4:12] = 1
    image = np.repeat((mask*255)[:, :, None], 3, axis=2)
    x, y = transform(image, mask, 16, np.random.default_rng(17))
    assert x.shape == (3, 16, 16) and torch.equal(x[0] > 0, y.bool())
    assert torch.equal(transform(image, mask, 16)[1], torch.from_numpy(mask))
    with pytest.raises(ValueError, match="categorical"):
        transform(image, mask*8, 16)


def test_logits_losses_and_parameter_update():
    cls, seg = build("classification"), build("segmentation")
    x = torch.ones(2, 3, 32, 32)
    assert cls(x).shape == (2, 4)
    assert seg(x).shape == (2, 32, 32)
    logits = torch.zeros(1, 2, 2, requires_grad=True)
    target = torch.tensor([[[1, 0], [1, 0]]])
    assert segmentation_loss(logits, target, "bce").detach().item() == pytest.approx(np.log(2))
    assert segmentation_loss(logits, target, "bce_dice").detach().item() == pytest.approx(np.log(2)+.4)
    segmentation_loss(logits, target, "bce_dice").backward()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 0, 1]
    assert float(segmentation_loss(logits, torch.full_like(target, -1), "bce_dice")) == 0.
    optimizer = torch.optim.AdamW(cls.parameters())
    before = cls.head[-1].weight.detach().clone()
    config = training.Config("classification", epochs=1, patience=1)
    training.epoch(cls, [(x, torch.tensor([0, 1]))], config, "cpu", optimizer)
    assert not torch.equal(before, cls.head[-1].weight)
    before = cls.head[-1].weight.detach().clone()
    training.epoch(cls, [(x, torch.tensor([0, 1]))], config, "cpu")
    assert torch.equal(before, cls.head[-1].weight) and not cls.training


def test_metric_conventions():
    row = summarize(confusion([0, 0, 1, 1, -1], [0, 1, 1, 1, 1], 2, ignore=True))
    assert row["confusion"] == [[1, 1], [0, 2]]
    assert row["accuracy"] == .75 and row["iou"] == [.5, 2/3]
    assert summarize([[4, 0], [0, 0]])["iou"] == [1., None]


def test_frozen_encoder_keeps_batchnorm_and_learns_head():
    model = build("classification")
    model.encoder.requires_grad_(False)
    config = training.Config("classification", encoder="previous", frozen=True, epochs=1, patience=1)
    batch = [(torch.rand(2, 3, 16, 16), torch.tensor([0, 1]))]
    before = {key: value.detach().clone() for key, value in model.encoder.state_dict().items()}
    head = model.head[-1].weight.detach().clone()
    training.epoch(model, batch, config, "cpu", torch.optim.AdamW(model.head.parameters()))
    assert all(torch.equal(value, model.encoder.state_dict()[key]) for key, value in before.items())
    assert not torch.equal(head, model.head[-1].weight)


def test_resume_recovers_optimizer_scheduler_and_exact_weights(tmp_path, monkeypatch):
    class Tiny:
        epoch = 0

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 4

        def __getitem__(self, i):
            return torch.full((3, 16, 16), i/4), i % 2

    monkeypatch.setattr(training, "Objects", Tiny)
    config = training.Config("classification", size=16, epochs=2, patience=2, batch=2)
    (tmp_path/"manifest.json").write_text("{}")
    complete = training.train(tmp_path, tmp_path, "one", config, "cpu")
    actual_epoch = training.epoch
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError
        return actual_epoch(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(training, "epoch", interrupted)
        with pytest.raises(InterruptedError):
            training.train(tmp_path, tmp_path, "two", config, "cpu")
    recovered = training.train(tmp_path, tmp_path, "two", config, "cpu", resume=True)
    assert complete["history"] == recovered["history"]
    a, b = [training.load_local(tmp_path/name/"last.pt")["weights"] for name in ("one", "two")]
    assert all(torch.equal(value, b[key]) for key, value in a.items())


def test_dynamic_onnx_batch_and_generic_preprocessing(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    model = build("segmentation").eval()
    raster = np.zeros((16, 16, 3), np.uint8)
    raster[:, :, 2] = 255
    x, _ = transform(raster, None, 16)
    assert x[:, 0, 0].tolist() == [1, -1, -1]
    path = tmp_path/"test.onnx"
    torch.onnx.export(model, x[None], path, dynamo=False, opset_version=17,
                      input_names=["rgb"], dynamic_axes={"rgb": {0: "batch"}})
    onnx.checker.check_model(str(path))
    batch = x.repeat(2, 1, 1, 1)
    with torch.no_grad():
        expected = model(batch).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    actual = runtime.run(None, {"rgb": batch.numpy()})[0]
    assert np.allclose(actual, expected, atol=1e-5, rtol=0)
