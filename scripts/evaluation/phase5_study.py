"""Fit, freeze and score the source-grouped Phase 5 experiment."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from visual_quality.artifacts import canonical_bytes, load_frozen, save_json
from visual_quality.calibration import calibrate, fit_calibration
from visual_quality.dataset import read_source, verify_isolation
from visual_quality.features import GROUPS, quality_features
from visual_quality.metrics import probability_metrics
from visual_quality.models import Samples, binary_loss, predict_logits, probability
from visual_quality.selective import ranking, risk_coverage


PRIMARY = ("raw", "rule", "logistic_confidence", "logistic_quality", "logistic_combined", "mlp_combined")


def read_cache(path):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        images = [json.loads(line) for line in stream]
    if set(header["sources"]) != {row["source"] for row in images}:
        raise ValueError("Observation cache source list mismatch")
    verify_isolation(images)
    if len({(row["source"], row["kind"], row["level"]) for row in images}) != len(images):
        raise ValueError("Repeated observations in cache")
    return header, images


def unpack(images):
    return [(row, det) for row in images for det in row["detections"]]


def samples(images, split):
    entries = unpack([row for row in images if row["split"] == split])
    return Samples(split, tuple(row["source"] for row, _ in entries),
                   tuple(det["features"] for _, det in entries), tuple(det["correct"] for _, det in entries))


def fit(header, images):
    from visual_quality.models import train_models

    training, development, calibration = (samples(images, name)
                                          for name in ("train", "development", "calibration"))
    models, traces = train_models(training, development, GROUPS)
    losses = {name: binary_loss(predict_logits(models[name], development.matrix(models[name]["features"])),
                                np.asarray(development.labels))
              for name in ("raw", "rule", "logistic_combined", "mlp_combined")}
    best = min(losses.values())
    selected = next(name for name in losses if losses[name] <= best + .002)
    maps = {name: fit_calibration(models[name], calibration, training, development)
            for name in ("raw", "rule", "logistic_combined", "mlp_combined")}
    return {
        "schema": 1, "annotation": header["annotation"], "checkpoint": header["checkpoint"],
        "sources": header["sources"], "selected": selected, "development_losses": losses,
        "models": models, "calibration": maps, "trials": traces,
        "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "opencv-contrib-python")},
        "fit_counts": {
            group.split: {"images": sum(row["split"] == group.split for row in images),
                          "emitted_sources": len(set(group.sources)), "emitted": len(group.labels),
                          "correct": sum(group.labels)}
            for group in (training, development, calibration)
        },
    }


def summary(values):
    return {"n": len(values), "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def detector_metrics(images):
    emitted = [det for row in images for det in row["detections"]]
    matched = [det["matched_iou"] for det in emitted if det["correct"]]
    localized = [det["localized_class_correct"] for det in emitted if det["localized_class_correct"] is not None]
    missed = sum(len(row["missed"]) for row in images)
    ratio = lambda a, b: a/b if b else None
    mean = lambda x: float(np.mean(x)) if x else None
    return {"images": len(images), "sources": len({row["source"] for row in images}), "emitted": len(emitted),
            "truth": len(matched)+missed, "correct": len(matched), "incorrect": len(emitted)-len(matched),
            "missed": missed, "precision": ratio(len(matched), len(emitted)),
            "recall": ratio(len(matched), len(matched)+missed),
            "matched_iou": mean(matched), "mean_best_iou": mean([det["best_iou"] for det in emitted]),
            "localized_count": len(localized), "localized_class_accuracy": mean(localized),
            "mean_confidence": mean([det["features"]["confidence"] for det in emitted])}


def subgroup_metrics(indices, labels, scores, sources):
    if not indices:
        return None
    return {"sources": len(set(sources[indices])),
            "models": {name: probability_metrics(p[indices], labels[indices]) for name, p in scores.items()}}


def _risk90(scores, labels):
    counts, positives, _ = ranking(scores, labels)
    n = np.searchsorted(counts, np.ceil(.90*len(labels)))
    return 1 - positives[n]/counts[n]


def bootstrap(scores, labels, sources, candidate):
    unique = np.unique(sources)
    if len(unique) < 20:
        return None
    buckets = [np.flatnonzero(sources == group) for group in unique]
    rng = np.random.default_rng(5051)
    draws = defaultdict(list)
    for sample in rng.integers(0, len(unique), (1000, len(unique))):
        idx = np.concatenate([buckets[j] for j in sample])
        y, raw, other = labels[idx], scores["raw"][idx], scores[candidate][idx]
        a, b = probability_metrics(raw, y), probability_metrics(other, y)
        draws["brier_gain"].append(a["brier"]-b["brier"])
        draws["ece_gain"].append(a["ece"]-b["ece"])
        draws["candidate_ece"].append(b["ece"])
        draws["raw_ece"].append(a["ece"])
        if a["roc_auc"] is not None:
            draws["auc_gain"].append(b["roc_auc"]-a["roc_auc"])
        draws["risk90_gain"].append(_risk90(raw, y)-_risk90(other, y))
    return {name: {"draws": len(values), "ci95": np.percentile(values, (2.5, 97.5)).tolist()}
            for name, values in draws.items()}


def resize_audit(images, manifest, directory):
    prefix = {image["source"] for image in images if image["kind"] == "original"}
    result = defaultdict(list)
    for row in manifest["sources"]:
        if row["source"] not in prefix:
            continue
        raster = read_source(directory / row["file_name"])
        for scale in (.25, .50, 1., 1.50):
            h, w = raster.shape[:2]
            down = cv2.resize(raster, (round(w*scale), round(h*scale)),
                              interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            quality, _ = quality_features(down, [])
            result[scale].append(quality)
    return {str(scale): {key: summary([row[key] for row in rows]) for key in rows[0]}
            for scale, rows in result.items()}


def score(header, images, frozen, manifest, directory):
    if (header["annotation"] != frozen["annotation"] or header["checkpoint"] != frozen["checkpoint"]
            or set(header["sources"]) & set(frozen["sources"]) or any(row["split"] != "test" for row in images)):
        raise ValueError("Evaluation requires a separate held-out cache with matching provenance")
    data = samples(images, "test")
    y, groups = np.asarray(data.labels), np.asarray(data.sources)
    scores, prediction_ms, size = {}, {}, {}
    for name, model in frozen["models"].items():
        x = data.matrix(model["features"])
        z = predict_logits(model, x)
        scores[name] = probability(model, x)
        for mapping, values in frozen["calibration"].get(name, {}).items():
            arm = f"{name}+{mapping}"
            scores[arm] = calibrate(values, z)
            elapsed = []
            for row in x[:250]:
                start = perf_counter()
                calibrate(values, predict_logits(model, row[None, :]))
                elapsed.append((perf_counter()-start)*1000)
            prediction_ms[arm] = summary(elapsed)
            size[arm] = len(canonical_bytes({"model": model, "calibration": values}))
        one = [x[i:i+1] for i in range(min(250, len(x)))]
        elapsed = []
        for row in one:
            start = perf_counter()
            probability(model, row)
            elapsed.append((perf_counter()-start)*1000)
        prediction_ms[name] = summary(elapsed)
        size[name] = len(canonical_bytes(model))

    candidate = frozen["selected"]
    if candidate != "raw":
        candidate += "+platt"
    slice_images = defaultdict(list)
    slice_pred = defaultdict(list)
    variant_groups = defaultdict(list)
    for row in images:
        slice_images["all"].append(row)
        slice_images[row["kind"]].append(row)
        if row["level"]:
            slice_images["synthetic"].append(row)
            slice_images[f"level_{row['level']}"].append(row)
        variant_groups[f"{row['kind']}/{row['level']}"].append(row)
    for i, (row, det) in enumerate(unpack(images)):
        slice_pred["all"].append(i)
        slice_pred[row["kind"]].append(i)
        slice_pred["class/"+det["class"]].append(i)
        if row["level"]:
            slice_pred["synthetic"].append(i)
            slice_pred[f"level_{row['level']}"].append(i)

    category = defaultdict(lambda: {"truth": 0, "missed": 0, "correct": 0, "emitted": 0})
    for row in images:
        misses = set(row["missed"])
        for obj in row["truth"]:
            category[obj["class"]]["truth"] += 1
            category[obj["class"]]["missed"] += int(obj["id"] in misses)
        for det in row["detections"]:
            category[det["class"]]["emitted"] += 1
            category[det["class"]]["correct"] += det["correct"]
    for counts in category.values():
        counts["recall"] = counts["correct"]/counts["truth"] if counts["truth"] else None
        counts["precision"] = counts["correct"]/counts["emitted"] if counts["emitted"] else None

    compared = {name: scores[name] for name in dict.fromkeys((*PRIMARY, candidate))}
    paired = {name: bootstrap(scores, y, groups, name)
              for name in dict.fromkeys(("logistic_combined+platt", "mlp_combined+platt", candidate))
              if name != "raw"}
    return {
        "selected_candidate": candidate, "provenance": header,
        "detector": {name: detector_metrics(rows) for name, rows in slice_images.items()},
        "detector_by_severity": {name: detector_metrics(rows) for name, rows in variant_groups.items()},
        "detector_by_category": dict(category),
        "metrics": {name: probability_metrics(p, y, curves=name in PRIMARY or "+" in name)
                    for name, p in scores.items()},
        "slices": {name: subgroup_metrics(idx, y, compared, groups) for name, idx in slice_pred.items()},
        "risk_coverage": {name: risk_coverage(scores[name], y) for name in dict.fromkeys((*PRIMARY, candidate))},
        "bootstrap": paired,
        "bootstrap_by_evidence": {
            name: {candidate_name: bootstrap({key: p[idx] for key, p in scores.items()}, y[idx], groups[idx],
                                             candidate_name)
                   for candidate_name in paired}
            for name in ("original", "synthetic") if (idx := slice_pred[name])
        },
        "quality_by_severity": {
            name: {key: summary([row["quality"][key] for row in rows]) for key in rows[0]["quality"]}
            for name, rows in variant_groups.items()
        },
        "native_resize": resize_audit(images, manifest, directory),
        "feature_ms": summary([row["feature_ms"] for row in images]),
        "detector_ms": summary([row["detector_ms"] for row in images]),
        "prediction_ms": prediction_ms, "model_bytes": size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.stage == "fit" and args.frozen.exists()):
        parser.error("Use fresh output files")
    cv2.setNumThreads(1)
    if args.stage == "fit":
        header, images = read_cache(args.root / "development.jsonl")
        start = perf_counter()
        result = fit(header, images)
        elapsed = perf_counter()-start
        save_json(args.frozen, result)
        save_json(args.output, {"training_seconds": elapsed, "frozen_bytes": args.frozen.stat().st_size,
                                "frozen_sha256": sha256(args.frozen.read_bytes()).hexdigest()})
    else:
        frozen = load_frozen(args.frozen)
        header, images = read_cache(args.root / "test.jsonl")
        manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
        result = score(header, images, frozen, manifest, args.root / "originals")
        result["frozen_sha256"] = sha256(args.frozen.read_bytes()).hexdigest()
        save_json(args.output, result)


if __name__ == "__main__":
    main()
