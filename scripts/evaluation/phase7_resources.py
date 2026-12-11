"""Measure Phase 5/6 resource gates on identical clean KITTI prefixes."""
from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from object_postprocessing.suppression import suppress
from scripts.evaluation.benchmark_phase3 import get_peak
from scripts.evaluation.phase7_study import (BASELINE, PHASE5, bindings, decode, distribution, make_model,
                                             manifest_from, options, probability_scores)
from video_tracking.tracker import Detection
from video_tracking.video import Frame
from visual_quality.artifacts import load_frozen, save_json


def worker(root, checkpoint, arm):
    manifest = manifest_from(root)
    model = make_model(checkpoint)
    configs = options()
    config = configs.get(arm, BASELINE)
    frozen = load_frozen(PHASE5)
    samples, features, probabilities = [], [], []
    rows = [row for clip in manifest["clips"] for row in clip["frames"][:3]]
    warmup = 3
    for i, row in enumerate([*rows[:warmup], *rows]):
        image = decode(root, row, verify=True)
        blob, mapping = model.preprocess(Frame(i, i/10, "kitti", image))
        heads = model.infer_heads(blob)
        start = perf_counter_ns()
        boxes, scores = model.decode_candidates(heads, mapping, confidence=.05)
        scores = scores[:, 0]
        choice = suppress(boxes, scores, np.full(len(scores), "car"), config)
        detections = [Detection(tuple(boxes[j]), float(score), (("car", float(score)),))
                      for j, score in zip(choice.indices, choice.scores, strict=True)]
        finish = perf_counter_ns()
        if arm == "learned":
            _, feature_ms, model_ms = probability_scores(image, detections, frozen)
            if i >= warmup:
                features.append(feature_ms)
                if detections:
                    probabilities.append(model_ms/len(detections))
        if i >= warmup:
            samples.append((finish-start)/1e6)
    return {"samples_ms": samples, "peak_bytes": get_peak(),
            "feature_ms": features, "probability_ms_per_detection": probabilities}


def run(root, checkpoint, dest):
    profiles = {arm: [] for arm in (*options(), "learned")}
    rng = Random(7074)
    for repeat in range(2):
        order = list(profiles)
        rng.shuffle(order)
        for arm in order:
            command = [sys.executable, "-m", "scripts.evaluation.phase7_resources",
                       str(root), str(checkpoint), str(dest), "--arm", arm]
            profiles[arm].append(json.loads(subprocess.check_output(command)))
        print(f"Completed isolated resource block {repeat+1}/2", flush=True)
    result = {}
    for arm, runs in profiles.items():
        peaks = [run["peak_bytes"] for run in runs if run["peak_bytes"] is not None]
        result[arm] = {"postprocess": distribution([ms for run in runs for ms in run["samples_ms"]]),
                       "peak_bytes": max(peaks) if len(peaks) == len(runs) else None,
                       "replicates": [{"peak_bytes": run["peak_bytes"], **distribution(run["samples_ms"])}
                                      for run in runs]}
        if arm == "learned":
            for field in ("feature_ms", "probability_ms_per_detection"):
                result[arm][field] = distribution([ms for run in runs for ms in run[field]])
    save_json(dest, {"inputs": bindings(root), "arms": result, "warmup_frames": 3, "frames_per_rep": 63,
                     "scope": "fresh process per arm and repetition, paired first three frames per sequence, "
                              "full candidate decode, suppression and emission materialization"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("root", "checkpoint", "dest"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--arm", choices=("A", "B", "I", "I_floor_matched", "learned"))
    args = parser.parse_args()
    if args.arm:
        print(json.dumps(worker(args.root, args.checkpoint, args.arm)))
    else:
        run(args.root, args.checkpoint, args.dest)
