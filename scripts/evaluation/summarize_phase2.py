"""Evaluate the predeclared promotion gates from sanitized Phase 2 artifacts."""
from argparse import ArgumentParser
from pathlib import Path

from .phase1_common import read, write


def promote(root):
    current = read(root / "holdout.json")["results"]
    groups = read(root / "groups.json")["results"]
    small_key = "le_20_px"
    before = current["single"]
    base_group = groups["single"]
    base_memory = read(root / "memory-single.json")["isolated_process_peak_bytes"]
    outcomes = {}
    for key, row in current.items():
        if key == "single":
            continue
        path = root / f"memory-{key}.json"
        memory = read(path)["isolated_process_peak_bytes"] if path.exists() else None
        shift = row["height_buckets"][small_key]["recall"] - before["height_buckets"][small_key]["recall"]
        low, high = row["small_recall_delta_bootstrap95"]
        group = groups.get(key)
        checks = {
            "small_recall": shift >= .05 and low > 0,
            "overall_recall": row["recall"] >= before["recall"]-.01,
            "fp_per_image": row["fp_per_image"] <= before["fp_per_image"]+.15,
            "duplicate_fp_fraction": row["duplicate_fp_fraction"] <= before["duplicate_fp_fraction"]+.01,
            "detector_p95": row["latency"]["p95_ms"] <= 1.5*before["latency"]["p95_ms"],
            "process_memory": None if memory is None else memory <= base_memory+256*2**20,
            "complete_pipeline_p95": None if group is None else group["latency"]["p95_ms"] <=
                1.5*base_group["latency"]["p95_ms"],
            "recognition": None if group is None else (group["known_correct"] >= base_group["known_correct"]-1 and
                group["unknown_correct"] >= base_group["unknown_correct"]-1 and
                group["unknown_false_accept"] <= base_group["unknown_false_accept"]+1 and
                group["alignment_errors"]+group["embedding_errors"] <=
                base_group["alignment_errors"]+base_group["embedding_errors"]),
        }
        outcomes[key] = {"small_recall_delta": shift, "small_recall_interval": [low, high],
                         "peak_delta_bytes": None if memory is None else memory-base_memory,
                         "checks": checks, "all_measured_gates_pass": all(v is True for v in checks.values())}
    passing = [key for key, row in outcomes.items() if row["all_measured_gates_pass"]]
    return {"baseline": "single", "eligible": passing,
            "chosen_default": "single" if not passing else None,
            "gate_table": outcomes, "scope": "Protocol gates on screened WIDER FACE and 10 LFW composites; "
            "resource limit correctness checked separately by unit/integration tests."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/research/phase2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, promote(args.root))
