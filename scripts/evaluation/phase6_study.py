"""Development selection and frozen held-out evaluation of generic postprocessing."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from object_postprocessing.evaluation import (evaluate_image, micro_pr, official_subset, paired_bootstrap,
                                             summarize)
from object_postprocessing.suppression import Config, suppress
from scripts.evaluation.phase6_data import overlap_flags
from video_tracking.association import iou_matrix
from video_tracking.neural import COCO
from visual_quality.artifacts import load_frozen, save_json
from visual_quality.calibration import calibrate
from visual_quality.metrics import probability_metrics
from visual_quality.models import as_logits

FLOORS = (.05, .10, .15, .20, .25, .30, .40, .50, .60, .70)
A = Config("native")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flags_for(row):
    same, different = overlap_flags(row["truth"])
    flags = {}
    for i, a in enumerate(row["truth"]):
        x, y, x2, y2 = a["box"]
        flags[str(a["id"])] = [key for key, flag in (
            ("same", same[i].any()), ("different", different[i].any()),
            ("crowded", same[i].any() or different[i].any()), ("small", (x2-x)*(y2-y) < 32**2),
            ("boundary", x == 0 or y == 0 or x2 == row["width"] or y2 == row["height"]),
            ("dense", len(row["truth"]) >= 3),
        ) if flag]
    return flags


def prepare(root, part):
    manifest_path = root / "manifest.json"
    manifest = read(manifest_path)
    cache = read(root / f"{part}.json")
    if cache["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Candidate cache does not match dataset manifest")
    sources = [row for row in manifest["sources"] if row["split"] == part]
    if [row["source"] for row in sources] != [item["source"] for item in cache["rows"]]:
        raise ValueError("Missing or out-of-order candidate cache")
    labels = np.array(cache["labels"])
    entries = []
    for row, obs in zip(sources, cache["rows"], strict=True):
        scores = np.asarray(obs["allowed"], dtype=np.float32).reshape(-1, len(labels))
        entries.append({"meta": row, "flags": flags_for(row), "boxes": np.array(obs["boxes"]).reshape(-1, 4),
                        "scores": scores.max(axis=1), "classes": labels[np.argmax(scores, axis=1)],
                        "winners": np.array([COCO[i] for i in obs["winners"]]), "native": obs["native"]})
    return manifest, cache, entries


def emissions(boxes, scores, classes, config, *, mapping=None, gate=None):
    original = np.arange(len(boxes))
    if gate is not None:
        original = original[gate]
        boxes, scores, classes = boxes[gate], scores[gate], classes[gate]
    selected = suppress(boxes, scores, classes, config)
    values = selected.scores if mapping is None else calibrate(mapping, as_logits(selected.scores))
    return [{"box": boxes[index].tolist(), "class": str(classes[index]), "score": float(score),
             "raw_score": float(scores[index]), "candidate": int(original[index])}
            for index, score in zip(selected.indices, values)]


def evaluate(entries, config, mapping=None, winner_gate=False):
    sample = []
    for data in entries:
        predicted = emissions(data["boxes"], data["scores"], data["classes"], config, mapping=mapping,
                              gate=data["classes"] == data["winners"] if winner_gate else None)
        sample.append(evaluate_image(predicted, data["meta"]["truth"], data["flags"]))
    return sample


def pack(results, entries, manifest, *, advanced=False):
    metrics = summarize(results)
    if advanced:
        metrics.update(official_subset(results, [item["meta"] for item in entries], manifest["categories"]))
        metrics["pr_curve_micro"] = micro_pr(results)
    return metrics


def check_baseline(native_rows, entries):
    for row, item in zip(native_rows, entries, strict=True):
        observed = row["outcomes"]
        baseline = item["native"]
        if ([(d["score"], d["class"]) for d in observed] != [(d["score"], d["class"]) for d in baseline]
                or not np.allclose([d["box"] for d in observed], [d["box"] for d in baseline], rtol=0, atol=1e-6)):
            raise ValueError("Common candidate replay failed exact native score/class parity")


def select(entries, manifest):
    grid = {}
    for floor in FLOORS:
        cfg = Config("native", floor)
        grid[str(floor)] = pack(evaluate(entries, cfg), entries, manifest, advanced=True)
    floor = max(FLOORS, key=lambda value: (grid[str(value)]["f1"], grid[str(value)]["recall"], -value))
    arms = {"A": A, "B": Config("native", floor)}
    families = {"C": [Config("hard", floor, v) for v in (.40,.50,.60,.70)],
                "D": [Config("linear", floor, v) for v in (.40,.50,.60)],
                "E": [Config("gaussian", floor, sigma=v) for v in (.30,.50,.70)],
                "F": [Config("diou", floor, v) for v in (.35,.45,.55)]}
    trials = {}
    metrics = {"A": grid[str(A.floor)], "B": grid[str(floor)]}
    for name, options in families.items():
        stats = [pack(evaluate(entries, cfg), entries, manifest) for cfg in options]
        trials[name] = [{"configuration": asdict(cfg), "metrics": stat} for cfg, stat in zip(options, stats)]
        index = max(range(len(options)), key=lambda i: (stats[i]["f1"], stats[i]["groups"]["crowded"]["recall"], -i))
        arms[name], metrics[name] = options[index], stats[index]
    keys = [key for key in ("B","C","D","E","F") if (
        metrics[key]["recall"] >= metrics["B"]["recall"]-.02 and
        metrics[key]["fp_per_image"] <= metrics["B"]["fp_per_image"]+.15)]
    combined = max(keys, key=lambda key: (metrics[key]["groups"]["crowded"]["recall"], metrics[key]["f1"]))
    arms.update(H=arms["B"], I=arms[combined])
    return {"arms": {key: asdict(cfg) for key, cfg in arms.items()},
            "combined_from": combined, "development_grid": grid, "development_families": trials}


def missed_opportunity(rows, entries):
    result = {"no_class_correct_localization_at_05": 0, "eligible_only_below_10": 0,
              "eligible_at_10_before_nms": 0}
    for row, item in zip(rows, entries, strict=True):
        missed = [obj for obj in item["meta"]["truth"] if obj["id"] in row["missed"]]
        ious = iou_matrix([obj["box"] for obj in missed], item["boxes"])
        for i, obj in enumerate(missed):
            candidate = (ious[i] >= .50) & (item["classes"] == obj["class"])
            if not candidate.any():
                result["no_class_correct_localization_at_05"] += 1
            elif not (candidate & (item["scores"] >= .10)).any():
                result["eligible_only_below_10"] += 1
            else:
                result["eligible_at_10_before_nms"] += 1
    return result


def compare(entries, manifest, frozen):
    mapping = frozen["platt"]
    predicted = {key: evaluate(entries, Config(**cfg), mapping if key == "H" else None)
                 for key, cfg in frozen["arms"].items()}
    check_baseline(predicted["A"], entries)
    for b, h in zip(predicted["B"], predicted["H"], strict=True):
        if [d["candidate"] for d in b["outcomes"]] != [d["candidate"] for d in h["outcomes"]]:
            raise ValueError("Monotonic Platt decision changed the B emission set")
    if not all(np.all(np.diff([r["score"] for r in row["outcomes"]]) <= 0) for row in predicted["H"]):
        raise ValueError("Calibrated scores do not preserve detector ranking")
    matrices = [d for row in predicted["A"] for d in row["outcomes"]]
    y = np.array([d["correct"] for d in matrices])
    raw = np.array([d["score"] for d in matrices])
    diagnostic = evaluate(entries, A, winner_gate=True)
    return {
        "arms": {key: pack(rows, entries, manifest, advanced=True) for key, rows in predicted.items()},
        "confidence_sweep": {str(floor): pack(evaluate(entries, Config("native", floor)), entries, manifest, advanced=True)
                             for floor in FLOORS},
        "equal_floor_suppression": {
            key: pack(evaluate(entries, replace(Config(**frozen["arms"][key]), floor=.10)),
                      entries, manifest, advanced=True) for key in ("C", "D", "E", "F")
        },
        "bootstrap": {key: paired_bootstrap(predicted["A"], rows) for key, rows in predicted.items() if key != "A"},
        "baseline_missed_breakdown": missed_opportunity(predicted["A"], entries),
        "all_head_top_class_gate": pack(diagnostic, entries, manifest, advanced=True),
        "full_head_projection_changes": sum(int((data["classes"] != data["winners"]).sum()) for data in entries),
        "pre_nms_candidate_count": sum(len(data["boxes"]) for data in entries),
        "transfer_calibration": {"raw": probability_metrics(raw, y),
                                 "phase5_platt": probability_metrics(calibrate(mapping, as_logits(raw)), y)},
        "examples": examples(entries, predicted["A"]),
    }


def examples(entries, baseline):
    result = {}
    for item, row in zip(entries, baseline, strict=True):
        for det in row["outcomes"]:
            label = det["error"]
            if label in ("duplicate", "wrong_class", "localization") and label not in result:
                result[label] = {"source": item["meta"]["source"], "width": item["meta"]["width"],
                                 "height": item["meta"]["height"], "predicted": det,
                                 "truth": [{"box": a["box"], "class": a["class"]} for a in item["meta"]["truth"]]}
        if row["missed"] and "missed" not in result:
            result["missed"] = {"source": item["meta"]["source"], "width": item["meta"]["width"],
                                "height": item["meta"]["height"], "truth": [
                                    {"box": a["box"], "class": a["class"]}
                                    for a in item["meta"]["truth"] if a["id"] in row["missed"]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase5-frozen", type=Path)
    args = parser.parse_args()
    part = "development" if args.stage == "freeze" else "test"
    manifest, cache, entries = prepare(args.root, part)
    frozen_path = args.root/"frozen.json"
    if args.stage == "freeze":
        if args.phase5_frozen is None:
            parser.error("Supply the trusted local Phase 5 artifact")
        previous = load_frozen(args.phase5_frozen)
        mapping = previous["calibration"]["raw"]["platt"]
        if mapping["weights"][0] <= 0:
            raise ValueError("Nonmonotonic calibration mapping")
        check_baseline(evaluate(entries, A), entries)
        frozen = select(entries, manifest)
        floor = frozen["arms"]["B"]["floor"]
        save_json(frozen_path, {**frozen, "platt": mapping,
                                 "platt_floor": float(calibrate(mapping, as_logits(floor))),
                                 "phase5_sha256": digest(args.phase5_frozen),
                                 "manifest_sha256": cache["manifest_sha256"],
                                 "versions": {name: version(name) for name in
                                              ("numpy", "scipy", "opencv-contrib-python", "pycocotools")}})
    else:
        if cache["frozen_sha256"] != digest(frozen_path):
            raise ValueError("Held-out observations were not linked to this frozen selection")
        results = compare(entries, manifest, read(frozen_path))
        save_json(args.root/"results.json", {**results, "frozen_sha256": digest(frozen_path),
                                            "cache_sha256": digest(args.root/"test.json")})


if __name__ == "__main__":
    main()
