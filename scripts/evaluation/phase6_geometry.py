"""Synthetic counterexamples and bounded suppression/assignment scale benchmarks."""
import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

import numpy as np

from object_postprocessing.assignment import assign_objects, solve
from object_postprocessing.suppression import Config, suppress
from scripts.evaluation.phase1_common import peak_rss_bytes
from video_tracking.association import iou_matrix
from visual_quality.artifacts import save_json

ASSIGNMENT = ("confidence", "iou", "hungarian", "gated")


def box(x, y=0, name="car", score=.8):
    return {"box": (x, y, x+10, y+10), "class": name, "score": score}


def counterexamples():
    fixtures = {
        "competition": ([box(1, score=.95), box(-2)], [box(0), box(4)]),
        "duplicate": ([box(1), box(1), box(4)], [box(0), box(4)]),
        "class_veto": ([box(0, name="car"), box(4, name="dog")], [box(0, name="dog"), box(4, name="car")]),
        "partial_class_veto": ([box(1, name="dog"), box(2, name="car")], [box(1, name="car"), box(2, name="dog")]),
        "ambiguous": ([box(0), box(0)], [box(0), box(0), box(0)]),
        "no_valid": ([box(20), box(2, name="dog")], [box(0)]),
        "no_predictions": ([], [box(0)]),
    }
    return {
        name: {"predictions": p, "targets": t, "iou": iou_matrix([r["box"] for r in p], [r["box"] for r in t]).tolist(),
               "methods": {method: asdict(assign_objects(p, t, method)) for method in ASSIGNMENT}}
        for name, (p, t) in fixtures.items()
    }


def stats(values):
    return {"mean_ms": float(np.mean(values)), "p50_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "n": len(values)}


def measure(action, repeats=25):
    action()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = action()
        elapsed.append((perf_counter_ns()-start)/1e6)
    tracemalloc.start()
    try:
        action()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {**stats(elapsed), "allocator_traced_peak_bytes": peak}, result


def benchmark():
    rng = np.random.default_rng(6064)
    result = {}
    for n in (10,25,50,100,250,500):
        # Repeated spatial clusters produce both neighbors and distant candidates.
        starts = rng.integers(0, 7, (n, 2))*25 + rng.normal(0, 4, (n,2))
        boxes = np.column_stack((starts, starts + rng.uniform(9, 24, (n,2))))
        scores = rng.uniform(.08, .99, n)
        names = rng.integers(0, 4, n)
        m = n*3//4
        targets = boxes[:m] + np.tile(rng.normal(0, 2, (m, 2)), (1, 2))
        eligible = names[:, None] == names[:m]
        methods = {}
        for name in ("native", "hard", "linear", "gaussian", "diou"):
            config = Config(name, .05, .60, capacity=n, input_limit=500)
            timing, selected = measure(lambda: suppress(boxes, scores, names, config))
            methods[name] = {**timing, "pairs_compared": selected.comparisons, "retained": len(selected.indices)}
        for name in ASSIGNMENT:
            timing, solution = measure(lambda: solve(iou_matrix(boxes, targets), scores, eligible, method=name))
            methods[name] = {**timing, "geometry_pairs": n*m, "cost_matrix_shape": solution.matrix_shape,
                             "matched": len(solution.pairs), "summed_iou": solution.summed_iou}
        result[str(n)] = methods
    return {"rows": result, "process_peak_bytes": peak_rss_bytes(),
            "memory_scope": "tracemalloc captures Python and tracked array allocations per call; process high-water across the sweep"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save_json(args.output, {"fixtures": counterexamples(), "complexity": benchmark()})


if __name__ == "__main__":
    main()
