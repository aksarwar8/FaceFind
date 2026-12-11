"""Assemble the Phase 1 ablation with explicit timing and group-parity scopes."""
from argparse import ArgumentParser
from pathlib import Path
import math
import statistics

from .phase1_common import describe_ms, read, write


def phase(run, name):
    return [row for row in run["request_rows"] if row["phase"] == name]


def build(root):
    experiment = root / "phase1"
    frozen = read(root / "phase1-baseline.json")
    api = {"A": frozen, **{key: read(experiment / f"api-{key}.json") for key in "BCD"}}
    quality = read(experiment / "recognition.json")["results"]
    corrected = api["D"]["groups"]
    if not corrected or not sum(item["tp"] for item in corrected.values()):
        raise ValueError("The corrected XYWH-to-XYXY group score must be present")
    group_counts = {name: sum(g[name] for g in corrected.values())
                    for name in next(iter(corrected.values()))}
    scores = []
    labels = {"A": "Frozen default", "B": "Batch 2", "C": "AdaFace ORT intra-op 4",
              "D": "Batch 2 plus ORT intra-op 4"}
    group_digests = {r["case"]: r["digest"] for r in phase(frozen, "group_evaluation")}
    for key, run in api.items():
        if run["input_sizes"] != frozen["input_sizes"] or run["gallery_count"] != frozen["gallery_count"]:
            raise ValueError("The API benchmark workloads differ")
        warm = phase(run, "warm")
        traced = [row for row in warm if row["timings"] is not None]
        calls = sum(r["timings"]["recognizer_session_run"]["calls"] for r in traced)
        cap = run["settings"]["batch"]
        if cap not in (1, 2):
            raise ValueError("Phase 1 ablation call estimator expects batch 1 or 2")
        predicted = sum(math.ceil(r["face_count"] / cap) for r in warm)
        if calls != sum(math.ceil(r["face_count"] / cap) for r in traced):
            raise ValueError("Unexpected measured model call count")
        group_parity = {r["case"]: r["digest"] for r in phase(run, "group_evaluation")} == group_digests
        pairs = phase(run, "concurrent_pair")
        scores.append({
            "configuration": key, "name": labels[key], "batch_cap": cap, "intra_threads": run["settings"]["intra"],
            "warm_client": run["warm_client"], "warm_backend": run["warm_backend"],
            "warm_faces": sum(r["face_count"] for r in warm),
            "calls_calculated_all_warm": predicted, "calls_measured_on_traced_warm": calls,
            "traced_warm_requests": len(traced),
            "pipeline_faces_per_second": run["pipeline_faces_per_second"],
            "peak_working_set_bytes": run["peak_process_working_set_bytes"],
            "model_init_ms": run["model_init_ms"], "server_ready_ms": run["startup_ms"],
            "concurrent_pair_wall": describe_ms([r["wall_ms"] for r in pairs]),
            "concurrent_health": describe_ms([r["health_ms"] for r in pairs]),
            "recognition": quality[key],
            "group_digest_parity": group_parity,
            "corrected_group_counts": group_counts if group_parity else None,
        })
    rows = phase(frozen, "warm")
    covered = [r for r in rows if r["timings"]]
    measured_residual = statistics.mean(r["original_backend_residual_ms"] for r in covered)
    return {"results": [*scores,
                        {"configuration": "E", "status": "Blocked: checkpoint derivative permission unestablished"},
                        {"configuration": "F", "same_as": "A", "status": "Retained production default"}],
            "baseline_residual_traced_requests": len(covered),
            "baseline_residual_legacy_boundary_ms": measured_residual,
            "baseline_residual_less_new_spans_ms": statistics.mean(r["residual_less_new_spans_ms"] for r in covered),
            "historical_127_ms_attribution": None,
            "scoring_correction": "Use D group counts after XYWH-to-XYXY conversion. A/B/C raw group count fields are invalid. "
                                  "The response digest comparison independently covers face number, geometry, confidence, "
                                  "identity, status and conflict.",
            "timing_ci": None,
            "timing_ci_reason": "Independent execution blocks, four unique images, and observable host drift."}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--research-dir", type=Path, default=Path("docs/research"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, build(args.research_dir))


if __name__ == "__main__":
    main()
