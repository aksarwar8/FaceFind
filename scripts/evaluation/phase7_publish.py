"""Verify the Phase 7 evidence bundle and apply earlier promotion gates."""
from argparse import ArgumentParser
from collections import Counter
from gzip import decompress
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.evaluation.phase4_trackeval import COMMIT
from scripts.evaluation.phase6_publish import regression
from scripts.evaluation.phase7_data import digest, read
from scripts.evaluation.phase7_study import CORRUPTIONS, RESEARCH, bindings
from visual_quality.artifacts import save_json


NUMERICAL_TOLERANCE = 1e-8


def check_cache_rows(first, second):
    """Require exact geometry, scores, transforms and provenance. Compare learned scores numerically."""
    count, maximum = 0, 0.
    for a, b in zip(first, second, strict=True):
        if a["index"] != b["index"] or a["variants"].keys() != b["variants"].keys():
            raise ValueError("Fresh cache frame or corruption alignment changed")
        conditions_a, conditions_b = ({"clean": row["clean"], **row["variants"]} for row in (a, b))
        for name, cell in conditions_a.items():
            other = conditions_b[name]
            if ({k: v for k, v in cell.items() if k != "probabilities"} !=
                    {k: v for k, v in other.items() if k != "probabilities"}):
                raise ValueError("Fresh cache geometry, confidence or transform changed")
            left, right = (np.asarray(row["probabilities"]).reshape(-1, 3) for row in (cell, other))
            if left.shape != right.shape or not np.array_equal(left[:, :2], right[:, :2]):
                raise ValueError("Fresh cache raw or confidence-only score changed")
            difference = np.abs(left[:, 2]-right[:, 2])
            if not np.isfinite(difference).all():
                raise ValueError("Nonfinite probability in fresh cache")
            count += int(np.count_nonzero(difference))
            maximum = max(maximum, float(difference.max(initial=0.)))
    if maximum > NUMERICAL_TOLERANCE:
        raise ValueError(f"Fresh learned probabilities exceeded tolerance: {maximum}")
    return count, maximum


def metric_drift(first, second):
    if type(first) is not type(second):
        raise ValueError("Fresh score changed metric types")
    if isinstance(first, dict):
        if first.keys() != second.keys():
            raise ValueError("Fresh score changed metric keys")
        return max((metric_drift(first[key], second[key]) for key in first), default=0.)
    if isinstance(first, list):
        return max((metric_drift(a, b) for a, b in zip(first, second, strict=True)), default=0.)
    if isinstance(first, float):
        return abs(first-second)
    if first != second:
        raise ValueError("Fresh score changed a discrete result")
    return 0.


def lower(result):
    return result["ci"][0] if result["valid_draws"] >= 1900 and result["ci"] is not None else None


def at_least(value, limit):
    return None if value is None else value >= limit


def gated(checks):
    status = "fails" if False in checks.values() else "missing_evidence" if None in checks.values() else "passes"
    return {"checks": checks, "status": status}


def tracker_gates(tracking, runtime):
    baseline, timing = tracking["greedy"], runtime["arms"]["greedy"]
    result = {}
    for arm in ("sort", "two_stage", "greedy_2", "greedy_3"):
        row, time = tracking[arm], runtime["arms"][arm]
        idf1 = row["IDF1"]-baseline["IDF1"]
        mota = row["MOTA"]-baseline["MOTA"]
        id_lower = lower(row["IDF1_simultaneous"])
        if arm.startswith("greedy_"):
            per_sequence = [seq["IDSW"]-baseline["per_sequence"][name]["IDSW"]
                            for name, seq in row["per_sequence"].items()]
            checks = {"detector_calls_reduced": time["calls"] < timing["calls"],
                      "p95_reduced": time["p95_ms"] < timing["p95_ms"],
                      "idf1_loss_within_budget": idf1 >= -.03,
                      "simultaneous_idf1_lower_within_budget": at_least(id_lower, -.03),
                      "mota_loss_within_budget": mota >= -.05,
                      "mota_lower_within_budget": at_least(lower(row["paired_vs_greedy"]["MOTA"]), -.05),
                      "adds_at_most_one_switch_per_clip": max(per_sequence) <= 1}
        else:
            checks = {"idf1_gain_at_least_0.02": idf1 >= .02,
                      "simultaneous_idf1_lower_above_zero": None if id_lower is None else id_lower > 0,
                      "mota_loss_at_most_0.02": mota >= -.02,
                      "p95_at_most_1.15_times": time["p95_ms"] <= 1.15*timing["p95_ms"]}
        result[arm] = gated(checks)
    camera, sort = tracking["sort_camera"], tracking["sort"]
    groups = camera["motion_strata"]
    moving, stationary = (groups[group]["metrics"] for group in ("moving", "stationary"))
    base_moving, base_stationary = (sort["motion_strata"][group]["metrics"]
                                    for group in ("moving", "stationary"))
    result["sort_camera"] = gated({
        "moving_idf1_gain_at_least_0.02": (moving["IDF1"]-base_moving["IDF1"] >= .02
                                         if moving and moving["IDF1"] is not None else None),
        "moving_mota_loss_at_most_0.02": (moving["MOTA"]-base_moving["MOTA"] >= -.02
                                        if moving and moving["MOTA"] is not None else None),
        "stationary_mota_loss_at_most_0.02": (stationary["MOTA"]-base_stationary["MOTA"] >= -.02
                                             if stationary and stationary["MOTA"] is not None else None),
        "p95_at_most_1.15_times": runtime["arms"]["sort_camera"]["p95_ms"] <=
        1.15*runtime["arms"]["sort"]["p95_ms"],
    })
    result["temporal_classes"] = gated({"genuine_multiclass_evidence": None})
    return result


def peak_gate(candidate, baseline):
    return candidate-baseline <= 64*2**20 if None not in (candidate, baseline) else None


def calibration_gates(calibration, resources, reproducible):
    clean = calibration["clean"]
    candidate = "learned_platt"
    contrast = clean["contrasts"][candidate]
    lower_bound = lower(contrast["brier_ci95"])
    risk = contrast["matched_risk"]
    supported = [calibration[name] for name in CORRUPTIONS
                 if calibration[name]["support"] >= 100 and calibration[name]["sequences_with_emissions"] >= 20]
    timings = resources["learned"]
    return gated({
        "auc_gain_at_least_0.01": at_least(contrast["auc_gain"], .01),
        "brier_gain_at_least_0.005_and_ci_above_zero": (
            contrast["brier_gain"] >= .005 and lower_bound > 0 if lower_bound is not None else None),
        "ece_no_worse": clean["arms"][candidate]["ece"] <= clean["arms"]["raw"]["ece"],
        "matched_risk_gain_at_least_0.01": at_least(risk["risk_gain"] if risk else None, .01),
        "supported_corruptions_brier_loss_at_most_0.03": (
            all(row["contrasts"][candidate]["brier_gain"] >= -.03 for row in supported) if supported else None),
        "independent_genuine_occlusion": calibration["car_occlusion_present"]["support"] > 0,
        "same_cache_and_fresh_reproduction": reproducible,
        "feature_p95_at_most_15ms": timings["feature_ms"]["p95_ms"] <= 15,
        "probability_p95_at_most_1ms_per_detection": timings["probability_ms_per_detection"]["p95_ms"] <= 1,
        "incremental_process_memory_at_most_64mib": peak_gate(timings["peak_bytes"],
                                                               resources["A"]["peak_bytes"]),
    })


def suppression_gates(clean, resources, tests_passed):
    base = clean["arms"]["A"]
    results = {}
    for arm in ("B", "I", "I_floor_matched"):
        row, delta = clean["arms"][arm], clean["paired_vs_A"][arm]
        precision, crowding = lower(delta["precision"]), lower(delta["crowded_recall"])
        results[arm] = gated({
            "meaningful_gain_and_ci_above_zero": (
                (precision is not None and precision > 0 and row["precision"]-base["precision"] >= .10) or
                (crowding is not None and crowding > 0 and
                 row["groups"]["crowded"]["recall"]-base["groups"]["crowded"]["recall"] >= .05)),
            "recall_loss_at_most_0.02": row["recall"]-base["recall"] >= -.02,
            "duplicates_reduced_and_fraction_no_worse": (
                base["duplicates_per_frame"] > 0
                and row["duplicates_per_frame"] <= .9*base["duplicates_per_frame"]
                and row["duplicate_fraction"] <= base["duplicate_fraction"]),
            "no_increase_in_fp_per_frame": row["fp_per_frame"] <= base["fp_per_frame"],
            "additional_postprocess_p95_at_most_5ms": (
                resources[arm]["postprocess"]["p95_ms"]-resources["A"]["postprocess"]["p95_ms"] <= 5),
            "incremental_process_memory_at_most_64mib": peak_gate(resources[arm]["peak_bytes"],
                                                                  resources["A"]["peak_bytes"]),
            "previous_unmatched_regression_verified": tests_passed,
            "same_tracking_and_recognition_paths": True,
        })
    return results


def historical_audit():
    historical = ("phase1/selections.json", "phase1/recognition.json", "phase2/promotion.json",
                  "phase2/selection.json", "phase3/selection.json", "phase4/recorded-targets.json",
                  "phase4/recorded-target-results.json", "phase5/promotion.json", "phase5/reproduction.json",
                  "phase6/promotion.json", "phase6/score-replay.json", "phase6-review.json")
    hashes = {name: digest(RESEARCH/name) for name in historical}
    for path in sorted(RESEARCH.glob("PHASE[1-6]*.md"))+sorted(RESEARCH.glob("phase[1-6]-protocol.md")):
        hashes[path.name] = digest(path)
    return {"historical_files_sha256": hashes,
            "confirmed_dispositions": {"phase2": read(RESEARCH/"phase2/promotion.json")["chosen_default"],
                                       "phase3_tracker": read(RESEARCH/"phase3/selection.json")["selected"],
                                       "phase3_interval": read(RESEARCH/"phase3/selection.json")["interval"],
                                       "phase5": read(RESEARCH/"phase5/promotion.json")["selected_for_use"],
                                       "phase6": read(RESEARCH/"phase6/promotion.json")["selected"]}}


def publish(root, destination):
    results = root/"quality-a.json"
    runtime = read(root/"runtime.json")
    resources = read(root/"resources.json")
    content = read(results)
    manifest = read(root/"manifest.json")
    cache_a, cache_b = (read(root/name/"cache.json") for name in ("cache-a", "cache-b"))
    inputs = bindings(root)
    bound = (content["inputs"], runtime["inputs"], resources["inputs"], cache_a["inputs"], cache_b["inputs"])
    if any(item != inputs for item in bound):
        raise ValueError("Run artifacts have different frozen inputs")
    for run, cache in (("cache-a", cache_a), ("cache-b", cache_b)):
        for name, checksum in cache["files"].items():
            if digest(root/run/name) != checksum:
                raise ValueError(f"Reproduction cache digest mismatch for {run}/{name}")
    if cache_a["files"].keys() != cache_b["files"].keys():
        raise ValueError("Fresh cache coverage differs")
    different_probabilities, largest_difference = 0, 0.
    for name, checksum in cache_a["files"].items():
        if cache_b["files"][name] == checksum:
            continue
        rows = [json.loads(decompress((root/run/name).read_bytes())) for run in ("cache-a", "cache-b")]
        count, maximum = check_cache_rows(*rows)
        different_probabilities += count
        largest_difference = max(largest_difference, maximum)
    fresh = read(root/"quality-b.json")
    fresh_calibration_delta = metric_drift(content["calibration"], fresh["calibration"])
    fresh_other_exact = ({k: v for k, v in content.items() if k != "calibration"} ==
                         {k: v for k, v in fresh.items() if k != "calibration"})
    sources = Counter(frame["sha256"] for clip in manifest["clips"] for frame in clip["frames"])
    reproducibility = {"same_cache_score_exact": digest(results) == digest(root/"quality-a-replay.json"),
                       "fresh_score_exact": digest(results) == digest(root/"quality-b.json"),
                       "fresh_candidate_caches_exact": cache_a["files"] == cache_b["files"],
                       "fresh_detection_tracking_and_provenance_exact": fresh_other_exact,
                       "fresh_calibration_passed_tolerance": fresh_calibration_delta <= NUMERICAL_TOLERANCE,
                       "maximum_calibration_metric_absolute_delta": fresh_calibration_delta,
                       "maximum_learned_probability_absolute_delta": largest_difference,
                       "different_learned_probabilities": different_probabilities,
                       "numerical_absolute_tolerance": NUMERICAL_TOLERANCE,
                       "repeated_source_bytes": sum(value-1 for value in sources.values())}
    if not (reproducibility["same_cache_score_exact"] and fresh_other_exact
            and reproducibility["fresh_calibration_passed_tolerance"]):
        raise ValueError(f"Reproduction failed: {reproducibility}")
    tests = regression(root/"python-regression.txt", root/"javascript-regression.txt")
    extraction = read(root/"cache-a/extraction-timing.json")
    decisions = {"tracking": tracker_gates(content["tracking"], runtime),
                 "calibration": calibration_gates(content["calibration"], resources["arms"], True),
                 "suppression": suppression_gates(content["detection"]["clean"], resources["arms"], True)}
    decisions["scope"] = "External transfer gate evidence on the frozen KITTI training windows"
    decisions["passing_tracker_arms"] = [arm for arm, decision in decisions["tracking"].items()
                                         if decision["status"] == "passes"]
    reproducibility.update({
        "inputs": inputs, "trackeval_commit": COMMIT,
        "repository_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "cache_sha256_by_sequence": cache_a["files"],
        "fresh_cache_sha256_by_sequence": cache_b["files"],
        "phase7_code_sha256": {path.as_posix(): digest(path) for path in
                              sorted(Path("scripts/evaluation").glob("phase7_*.py"))},
        "shared_evaluation_code_sha256": {
            path.as_posix(): digest(path) for path in sorted(
                [*Path("video_tracking").glob("*.py"), *Path("visual_quality").glob("*.py"),
                 *Path("object_postprocessing").glob("*.py"), Path("scripts/evaluation/phase4_trackeval.py"),
                 Path("requirements.txt"), Path("requirements-research.txt"), Path("tests/test_phase7_evaluation.py")])},
    })
    destination.mkdir(parents=True, exist_ok=False)
    for name, artifact in (("manifest", manifest), ("quality", content), ("runtime", runtime),
                           ("resources", resources), ("extraction-timing", extraction), ("promotion", decisions),
                           ("reproduction", reproducibility), ("regression", tests),
                           ("historical-audit", historical_audit())):
        save_json(destination/f"{name}.json", artifact)
    save_json(destination/"checksums.json",
              {"files": {path.name: digest(path) for path in sorted(destination.glob("*.json"))}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.root, args.destination)
