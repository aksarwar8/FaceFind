"""Interleaved complete NanoDet latency and isolated process peak working sets."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from object_postprocessing.suppression import Config, suppress
from scripts.evaluation.phase1_common import peak_rss_bytes
from scripts.evaluation.phase6_data import make_detector, read_image
from scripts.evaluation.phase6_geometry import stats
from scripts.evaluation.phase6_study import FLOORS, digest, emissions, prepare, read
from video_tracking.video import Frame
from visual_quality.artifacts import save_json


def run_one(detector, frame, config, mapping, arm):
    start = perf_counter_ns()
    blob, raster_map = detector.preprocess(frame)
    preprocessed = perf_counter_ns()
    heads = detector.infer_heads(blob)
    inferred = perf_counter_ns()
    if arm == "A":
        detector.decode(heads, raster_map)
        decoded = None
    else:
        boxes, scores = detector.decode_candidates(heads, raster_map, confidence=.05)
        decoded = perf_counter_ns()
        classes = np.array(detector.labels)[scores.argmax(axis=1)]
        emissions(boxes, scores.max(axis=1), classes, config, mapping=mapping)
    finished = perf_counter_ns()
    return {"preprocess_ms": (preprocessed-start)/1e6, "inference_ms": (inferred-preprocessed)/1e6,
            "postprocess_ms": (finished-inferred)/1e6, "total_ms": (finished-start)/1e6,
            "suppression_ms": (finished-decoded)/1e6 if decoded is not None else None}


def configurations(frozen):
    return {key: (Config(**config), frozen["platt"] if key == "H" else None)
            for key, config in frozen["arms"].items()}


def worker(root, checkpoint, arm):
    detector = make_detector(checkpoint)
    frozen = read(root/"frozen.json")
    cfg, mapping = configurations(frozen)[arm]
    sources = [row for row in read(root/"manifest.json")["sources"] if row["split"] == "test"]
    for row in sources:
        run_one(detector, Frame(0, 0, "still", read_image(root, row)), cfg, mapping, arm)
    return {"images": len(sources), "peak_bytes": peak_rss_bytes()}


def benchmark(root, checkpoint):
    test = read(root/"test.json")
    if test["frozen_sha256"] != digest(root/"frozen.json"):
        raise ValueError("Timing requires the frozen held-out candidate cache")
    detector = make_detector(checkpoint)
    frozen = read(root/"frozen.json")
    configs = configurations(frozen)
    sources = [row for row in read(root/"manifest.json")["sources"] if row["split"] == "test"]
    rng = np.random.default_rng(6065)
    warm = Frame(0, 0, "still", read_image(root, sources[0]))
    for arm, (cfg, mapping) in configs.items():
        run_one(detector, warm, cfg, mapping, arm)
    timings = {key: [] for key in configs}
    for _ in range(2):
        for i in rng.permutation(len(sources)):
            frame = Frame(0, 0, "still", read_image(root, sources[i]))
            for arm in rng.permutation(list(configs)):
                cfg, mapping = configs[arm]
                timings[arm].append(run_one(detector, frame, cfg, mapping, arm))
    command = [sys.executable, "-m", "scripts.evaluation.phase6_runtime", "--root", str(root),
               "--checkpoint", str(checkpoint)]
    memory = {}
    completed = {}
    for arm, (cfg, mapping) in configs.items():
        signature = (cfg, bool(mapping), arm == "A")
        if signature not in completed:
            completed[signature] = json.loads(subprocess.check_output([*command, "--arm", arm], text=True))
        memory[arm] = completed[signature]
    return {"timings": {arm: {field: stats([row[field] for row in rows]) if rows[0][field] is not None else None
                               for field in rows[0]} for arm, rows in timings.items()},
            "peak": memory, "threads": 1, "repeats": 2,
            "timing_scope": "Preprocess, fresh forward, decode and postprocess. Source file I/O excluded.",
            "memory_scope": "Windows process peak working set with 48 images in a fresh process per distinct path."}


def cached_sweep(root):
    _, cache, inputs = prepare(root, "test")
    if cache["frozen_sha256"] != digest(root/"frozen.json"):
        raise ValueError("Candidate cache freeze mismatch")
    frozen = read(root/"frozen.json")
    configs = {f"native/{floor}": Config("native", floor) for floor in FLOORS}
    configs.update({f"{arm}/0.1": replace(Config(**frozen["arms"][arm]), floor=.10) for arm in "CDEF"})
    timings = {name: [] for name in configs}
    rng = np.random.default_rng(6066)
    for cfg in configs.values():
        item = inputs[0]
        suppress(item["boxes"], item["scores"], item["classes"], cfg)
    for _ in range(4):
        for i in rng.permutation(len(inputs)):
            item = inputs[i]
            for key in rng.permutation(list(configs)):
                start = perf_counter_ns()
                suppress(item["boxes"], item["scores"], item["classes"], configs[key])
                timings[key].append((perf_counter_ns()-start)/1e6)
    return {"scope": "Candidate validation, score filtering and suppression on cached boxes; 4 interleaved repeats",
            "results": {key: stats(values) for key, values in timings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--cached-output", type=Path)
    args = parser.parse_args()
    if args.cached_output:
        save_json(args.cached_output, cached_sweep(args.root))
    elif args.checkpoint is None:
        parser.error("Supply the checkpoint for complete inference timing")
    elif args.arm:
        print(json.dumps(worker(args.root, args.checkpoint, args.arm)))
    else:
        save_json(args.root/"runtime.json", benchmark(args.root, args.checkpoint))


if __name__ == "__main__":
    main()
