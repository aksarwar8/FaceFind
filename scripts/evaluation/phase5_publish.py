"""Export reproducible Phase 5 research metrics, provenance and promotion decision."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil

from visual_quality.artifacts import canonical_bytes, save_json
from visual_quality.dataset import LEVELS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report_digest(raw):
    return sha256(canonical_bytes({k: v for k, v in raw.items() if k != "prediction_ms"})).hexdigest()


def promotion(results, memory, reproducible):
    name = results["selected_candidate"]
    raw = results["metrics"]["raw"]
    learned = results["metrics"][name]
    gain_auc = learned["roc_auc"] - raw["roc_auc"]
    gain_brier = raw["brier"] - learned["brier"]
    lower = results["bootstrap"][name]["brier_gain"]["ci95"][0] if name != "raw" else 0.
    raw_curve = results["risk_coverage"]["raw"]
    learned_curve = results["risk_coverage"][name]
    other = dict(zip(learned_curve["coverage"], learned_curve["risk"]))
    coverage, a, b = next((c, r, other[c]) for c, r in zip(raw_curve["coverage"], raw_curve["risk"])
                          if c >= .90 and c in other)
    supported = {}
    for kind in LEVELS:
        row = results["slices"].get(kind)
        if row and row["sources"] >= 20 and row["models"]["raw"]["n"] >= 100:
            supported[kind] = row["models"][name]["brier"] - row["models"]["raw"]["brier"]
    gates = {
        "heldout_auc_gain_at_least_0.01": gain_auc >= .01,
        "heldout_brier_gain_at_least_0.005_and_ci_excludes_zero": gain_brier >= .005 and lower > 0,
        "ece_no_worse": learned["ece"] <= raw["ece"],
        "matched_coverage_risk_gain_at_least_0.01": a-b >= .01,
        "no_supported_corruption_brier_loss_above_0.03": len(supported) == len(LEVELS)
        and max(supported.values()) <= .03,
        "feature_p95_at_most_15ms": results["feature_ms"]["p95"] <= 15.,
        "model_p95_at_most_1ms": results["prediction_ms"][name]["p95"] <= 1.,
        "additional_working_set_at_most_64MiB": memory["additional_peak_bytes"] <= 64*2**20,
        "frozen_fit_and_heldout_report_reproduced": reproducible,
        "independent_genuine_degradation": False,
    }
    return {
        "research_candidate": name, "selected_for_use": name if all(gates.values()) else "raw",
        "gates": gates, "auc_gain": gain_auc, "brier_gain": gain_brier,
        "brier_gain_ci95_lower": lower, "ece_gain": raw["ece"]-learned["ece"],
        "matched_coverage": {"coverage": coverage, "raw_risk": a, "learned_risk": b, "gain": a-b},
        "brier_loss_by_supported_corruption": supported,
    }


def variants(root):
    fields = ("source", "split", "kind", "level", "params", "raster_sha256")
    for name in ("development", "test"):
        with (root / f"{name}.jsonl").open(encoding="utf-8") as stream:
            next(stream)
            for line in stream:
                row = json.loads(line)
                yield canonical_bytes({key: row[key] for key in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "destination", "repeat-frozen", "repeat-results"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ("manifest", "frozen", "training", "memory"):
        source = args.root / f"{name}.json"
        with (args.destination / source.name).open("xb") as destination, source.open("rb") as origin:
            shutil.copyfileobj(origin, destination)
        hashes[name] = sha256(source.read_bytes()).hexdigest()
    with (args.destination / "variants.jsonl").open("xb") as output:
        for row in variants(args.root):
            output.write(row)
    hashes["variants"] = sha256((args.destination / "variants.jsonl").read_bytes()).hexdigest()

    results = read(args.root / "results.json")
    full = args.destination / "results.json.gz"
    with full.open("xb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as archive:
        archive.write(canonical_bytes(results))
    hashes["results_gzip"] = sha256(full.read_bytes()).hexdigest()
    summary = {**results, "metrics": {key: {k: v for k, v in row.items() if k not in ("roc", "pr")}
                                      for key, row in results["metrics"].items()},
               "risk_coverage": {key: value["points"] for key, value in results["risk_coverage"].items()}}
    save_json(args.destination / "summary.json", summary)
    hashes["summary"] = sha256((args.destination / "summary.json").read_bytes()).hexdigest()
    repeat_metrics = read(args.repeat_results)
    memory = read(args.root / "memory.json")
    repeat_fit_sha = sha256(args.repeat_frozen.read_bytes()).hexdigest()
    replay = {"first_fit_sha256": hashes["frozen"], "repeat_fit_sha256": repeat_fit_sha,
              "first_report_sha256_without_prediction_timing": report_digest(results),
              "repeat_report_sha256_without_prediction_timing": report_digest(repeat_metrics)}
    replay["passed"] = (hashes["frozen"] == repeat_fit_sha and
                        replay["first_report_sha256_without_prediction_timing"] ==
                        replay["repeat_report_sha256_without_prediction_timing"])
    save_json(args.destination / "promotion.json", promotion(results, memory, replay["passed"]))
    save_json(args.destination / "reproduction.json", {"artifacts_sha256": hashes, "replay": replay})


if __name__ == "__main__":
    main()
