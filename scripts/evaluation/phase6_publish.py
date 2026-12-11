"""Export Phase 6 numeric evidence and apply the frozen promotion criteria."""
import argparse
from pathlib import Path
import re
import shutil

from scripts.evaluation.phase6_study import digest, read
from visual_quality.artifacts import save_json


def regression(python_log, js_log):
    python_text = python_log.read_text(encoding="utf-8-sig")
    javascript = js_log.read_text(encoding="utf-8-sig")
    match = re.search(r"(\d+) passed, (\d+) skipped", python_text)
    js_pass = re.search(r"^# pass (\d+)", javascript, re.MULTILINE)
    js_fail = re.search(r"^# fail (\d+)", javascript, re.MULTILINE)
    if not match or not js_pass or not js_fail or " failed" in python_text or int(js_fail[1]):
        raise ValueError("Regression logs do not show a clean complete run")
    python, skips, js = int(match[1]), int(match[2]), int(js_pass[1])
    if python <= 215 or skips != 4 or js != 14:
        raise ValueError("Regression suite falls short of the recorded baseline")
    return {"python_passed": python, "python_existing_skips": skips, "javascript_passed": js}


def decision(results, runtime, geometry, tests):
    baseline = results["arms"]["A"]
    crowded = baseline["groups"]["crowded"]["recall"]
    table = {}
    for arm in ("B","C","D","E","F","H","I"):
        m = results["arms"][arm]
        ci = results["bootstrap"][arm]
        p_gain = m["precision"]-baseline["precision"]
        c_gain = m["groups"]["crowded"]["recall"]-crowded
        post_ms = runtime["timings"][arm]["postprocess_ms"]["p95_ms"]-runtime["timings"]["A"]["postprocess_ms"]["p95_ms"]
        memory = runtime["peak"][arm]["peak_bytes"]-runtime["peak"]["A"]["peak_bytes"]
        gates = {
            "meaningful_precision_or_crowded_gain": (
                p_gain >= .10 and ci["precision"]["ci95"][0] > 0) or (
                c_gain >= .05 and ci["crowded_recall"]["ci95"][0] > 0),
            "recall_loss_at_most_0.02": baseline["recall"]-m["recall"] <= .02,
            "duplicate_count_reduced_and_fraction_no_worse": (
                m["duplicates_per_image"] <= .9*baseline["duplicates_per_image"]
                and m["duplicate_fraction"] <= baseline["duplicate_fraction"]),
            "fp_per_image_no_increase": m["fp_per_image"] <= baseline["fp_per_image"],
            "added_postprocess_p95_within_5ms": post_ms <= 5,
            "added_peak_memory_within_64mib": memory <= 64*2**20,
            "unmatched_verified": not geometry["fixtures"]["no_valid"]["methods"]["gated"]["pairs"],
            "regression_verified": tests["python_passed"] > 215 and tests["javascript_passed"] == 14,
        }
        table[arm] = {"gates": gates, "precision_gain": p_gain, "crowded_recall_gain": c_gain,
                      "recall_delta": m["recall"]-baseline["recall"], "added_postprocess_p95_ms": post_ms,
                      "added_peak_bytes": memory}
    winner = next((arm for arm, row in table.items() if all(row["gates"].values())), "A")
    return {"selected": winner, "arms": table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "destination", "python-log", "js-log"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    evidence = regression(args.python_log,args.js_log)
    root = args.root
    outcome = decision(read(root/"results.json"), read(root/"runtime.json"), read(root/"geometry.json"), evidence)
    args.destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ("manifest", "audit", "audit-projection", "frozen", "results", "runtime", "geometry"):
        article = root / f"{name}.json"
        with article.open("rb") as source, (args.destination/article.name).open("xb") as target:
            shutil.copyfileobj(source, target)
        hashes[article.name] = digest(article)
    save_json(args.destination/"promotion.json", outcome)
    save_json(args.destination/"regression.json", evidence)
    save_json(args.destination/"checksums.json", {"files": hashes, "development_cache_sha256": digest(root/"development.json"),
                                                  "test_cache_sha256": digest(root/"test.json")})


if __name__ == "__main__":
    main()
