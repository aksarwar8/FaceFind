"""Evaluate frozen generic checkpoints against their independent final partition."""
from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np
import torch

from generic_vision.data import CLASSES, Objects, digest
from generic_vision.metrics import confusion, mean_defined, ratio, summarize
from generic_vision.models import build
from generic_vision.train import Config, epoch, init_device, load_local, loader, predictions
from visual_quality.artifacts import save_json


def checked_model(runs, row):
    path = runs/row["name"]/"best.pt"
    if digest(path) != row["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed after validation")
    state = load_local(path)
    config = Config(**row["config"])
    if state["binding"]["config"] != row["config"] or state["epoch"] != row["selected_epoch"]:
        raise ValueError("Checkpoint state disagrees with frozen selection")
    model = build(config.task)
    model.load_state_dict(state["weights"])
    return model.eval(), config


def histogram(x):
    return np.concatenate([np.histogram(channel, bins=16, range=(-1, 1), density=True)[0]
                           for channel in x.numpy()])


def baselines(root):
    train_c = Objects(root, "train", "classification", 64)
    test_c = Objects(root, "test", "classification", 64)
    hist, labels = zip(*[(histogram(x), y) for x, y in train_c], strict=True)
    labels = np.asarray(labels)
    hist = np.asarray(hist)
    means = np.stack([hist[labels == i].mean(0) for i in range(len(CLASSES))])
    x, y = zip(*[(histogram(x), y) for x, y in test_c], strict=True)
    guesses = np.square(np.asarray(x)[:, None, :]-means).sum(-1).argmin(-1)
    majority = np.full(len(y), np.bincount(labels).argmax())
    train_s = Objects(root, "train", "segmentation", 64)
    test_s = Objects(root, "test", "segmentation", 64)
    prior = np.asarray([y.numpy() for _, y in train_s]).mean(0) >= .5
    masks = np.asarray([y.numpy() for _, y in test_s])
    return {"classification": {"majority": summarize(confusion(y, majority, len(CLASSES))),
                               "histogram_centroid": summarize(confusion(y, guesses, len(CLASSES)))},
            "segmentation": {"foreground_everywhere": summarize(confusion(masks, np.ones_like(masks), 2)),
                             "spatial_prior": summarize(confusion(masks, np.broadcast_to(prior, masks.shape), 2))}}


def boundary_iou(truth, prediction):
    kernel = np.ones((3, 3), np.uint8)
    boundaries = [cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
                  for x in (truth, prediction)]
    a, b = boundaries
    return ratio(np.count_nonzero(a & b), np.count_nonzero(a | b))


@torch.inference_mode()
def inspect_classification(data, model, config):
    rows = []
    offset = 0
    for x, y in loader(data, config):
        guess = predictions(model(x), config.task).tolist()
        for target, predicted in zip(y.tolist(), guess, strict=True):
            source = data.rows[offset]
            rows.append({"source": source["id"], "truth": CLASSES[target], "predicted": CLASSES[predicted]})
            offset += 1
    return {"per_source": rows}


@torch.inference_mode()
def inspect_segmentation(data, model, config, images=None):
    rows, offset = [], 0
    for x, y in loader(data, config):
        pred = predictions(model(x), config.task).numpy()
        for truth, output in zip(y.numpy(), pred, strict=True):
            source = data.rows[offset]
            matrix = confusion(truth, output, 2)
            iou = summarize(matrix)["iou"][1]
            rows.append({"source": source["id"], "class": source["label"], "foreground_iou": iou,
                         "pixel_confusion": matrix.tolist(), "boundary_iou": boundary_iou(truth, output)})
            offset += 1
    if images:
        images.mkdir(parents=True, exist_ok=False)
        valid = sorted((row for row in rows if row["foreground_iou"] is not None),
                       key=lambda row: (row["foreground_iou"], row["source"]))
        extremes = (("failure", valid[0]), ("success", valid[-1]))
        for role, row in extremes:
            index = next(i for i, source in enumerate(data.rows) if row["source"] == source["id"])
            x, y = data[index]
            output = predictions(model(x[None]), config.task)[0].numpy()
            rgb = ((x.permute(1, 2, 0).numpy()+1)*127.5).round().astype(np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            overlay = bgr.copy()
            overlay[output.astype(bool)] = (.45*overlay[output.astype(bool)]+.55*np.array([0, 210, 255])).astype(np.uint8)
            for name, raster in (("input", bgr), ("truth", y.numpy()*255), ("prediction", output*255), ("overlay", overlay)):
                if not cv2.imwrite(str(images/f"{role}-{name}.png"), raster.astype(np.uint8)):
                    raise OSError("Example image write failed")
            source = data.rows[index]
            save_json(images/f"{role}-source.json",
                      {**row, "flickr_url": source["flickr_url"], "license": source["license"],
                       "coco_url": source["coco_url"], "edits": "source downsized and mask overlaid"})
    return {"mean_image_foreground_iou": mean_defined([row["foreground_iou"] for row in rows]),
            "mean_boundary_band_iou": mean_defined([row["boundary_iou"] for row in rows]),
            "images": len(rows), "per_source": rows}


def paired_intervals(result, frozen):
    """Resample within fixed ground-truth classes while keeping both arms paired."""
    code = {name: i for i, name in enumerate(CLASSES)}
    generator = np.random.default_rng(8082)
    intervals = {}
    for task, chosen in frozen["selected"].items():
        reference = "cnn_scratch" if task == "classification" else "unet_dice"
        first, second = (result[arm]["per_source"] for arm in (reference, chosen))
        if [row["source"] for row in first] != [row["source"] for row in second]:
            raise ValueError("Paired evaluation sources differ")
        truth = np.asarray([code[row.get("truth", row.get("class"))] for row in first])
        strata = [np.flatnonzero(truth == index) for index in range(len(CLASSES))]
        samples = np.column_stack([generator.choice(group, size=(2000, len(group))) for group in strata])
        if task == "classification":
            values = []
            for rows in (first,second):
                predicted = np.asarray([code[row["predicted"]] for row in rows])
                values.append((predicted[samples] == truth[samples]).mean(1))
            metric = "accuracy"
        else:
            values = []
            for rows in (first,second):
                cells = np.asarray([row["pixel_confusion"] for row in rows])[samples].sum(axis=1)
                values.append(cells[:, 1, 1]/(cells[:, 1, 1]+cells[:, 0, 1]+cells[:, 1, 0]))
            metric = "pooled_foreground_iou"
        intervals[task] = {"candidate": chosen, "reference": reference, "metric": metric,
                           "delta_ci95": np.quantile(values[1]-values[0], [.025, .975]).tolist(),
                           "source_stratified_draws": len(samples)}
    return intervals


def evaluate(root, runs, dest, examples):
    frozen = json.loads((runs/"frozen.json").read_bytes())
    if frozen["manifest_sha256"] != digest(root/"manifest.json"):
        raise ValueError("Held-out manifest differs from validation freeze")
    result = {}
    for name, row in frozen["runs"].items():
        model, config = checked_model(runs, row)
        data = Objects(root, "test", config.task, config.size)
        output = epoch(model, loader(data, config), config, "cpu")
        output.update(parameters=row["parameters"], checkpoint_bytes=row["checkpoint_bytes"])
        if config.task == "segmentation":
            output.update(inspect_segmentation(data, model, config,
                                              examples if name == frozen["selected"][config.task] else None))
        else:
            output.update(inspect_classification(data, model, config))
        result[name] = output
    save_json(dest, {"selected": frozen["selected"], "frozen_sha256": digest(runs/"frozen.json"),
                     "baselines": baselines(root), "heldout": result,
                     "paired_validation_selected_vs_scratch": paired_intervals(result, frozen),
                     "test_support": {name: 24 for name in CLASSES}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "runs", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    init_device("cpu", 3)
    evaluate(args.root, args.runs, args.dest, args.examples)
