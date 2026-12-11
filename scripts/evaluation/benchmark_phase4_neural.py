"""Measure real NanoDet inference on two licensed recorded-video excerpts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from video_tracking.bytetrack import ByteTrack
from video_tracking.neural import NanoDet
from video_tracking.runner import process_video
from video_tracking.temporal import TemporalConfig
from video_tracking.tracker import TrackerConfig
from video_tracking.video import VideoLimits, VideoReader
from .benchmark_phase3 import digest, get_peak, write


ASSETS = {
    "nanodet.onnx": "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186",
    "rush.webm": "bb587147edb58630b0025b1e86cc2bdfe85fc7caf1f2c8f179e4226749963e76",
    "train.webm": "3d20c009f994e6e3fda0643abf485b4c52ffd63575f8e9a654ab4285a8196064",
}
INTERVALS = (1, 2, 3, 5, 10)
EXCERPTS = {"train": (330, 24000/1001), "rush": (25, 25)}
FRAMES = 80


def clip(source, destination, start, fps):
    with destination.open("xb"):
        pass
    sink = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"MJPG"), fps, (960, 540))
    try:
        if not sink.isOpened():
            raise RuntimeError("MJPG writer unavailable")
        with VideoReader(source, VideoLimits(max_frames=start+FRAMES)) as reader:
            count = 0
            for frame in reader:
                if frame.index >= start:
                    sink.write(cv2.resize(frame.image, (960, 540), interpolation=cv2.INTER_AREA))
                    count += 1
        if count != FRAMES:
            raise RuntimeError(f"Expected {FRAMES} decoded frames, received {count}")
    finally:
        sink.release()


def config(name):
    mode = name.split("-")[0]
    return TrackerConfig(mode="greedy" if mode == "byte" else mode, high_score=.35, low_score=.10)


def run(assets, clip_path, name, interval, selected=None):
    cv2.setNumThreads(2)
    model = NanoDet(assets / "nanodet.onnx")
    options = {"config": config(name), "interval": interval, "camera": "camera" in name,
               "temporal": TemporalConfig(**selected) if "temporal" in name else None,
               "tracker_factory": ByteTrack if name == "byte" else None}
    process_video(clip_path, model, limits=VideoLimits(max_frames=3), **options)
    timings = []
    stages = Counter()
    started = perf_counter()

    def observer(frame, observations, outputs, event):
        timings.append(event["wall"])
        stages.update(event)

    summary = process_video(clip_path, model, observer=observer, **options)
    elapsed = perf_counter() - started
    return {**summary, "run_seconds": elapsed, "processing_fps": summary["frames"] / elapsed,
            "peak_working_set_bytes": get_peak(), "frame_ms": timings, "stage_totals_ms": dict(stages)}


def save_detections(assets, video, output):
    model = NanoDet(assets / "nanodet.onnx")
    confidence_bands = Counter()
    with output.open("x", encoding="utf-8") as stream, VideoReader(video) as reader:
        for frame in reader:
            detections = model.detect(model.preprocess(frame))
            for detection in detections:
                confidence_bands["high" if detection.score >= .35 else "low"] += 1
            stream.write(json.dumps({"frame_index": frame.index, "detections": [
                {"box": d.box, "score": d.score, "class_scores": dict(d.class_scores)} for d in detections]}) + "\n")
    return dict(confidence_bands)


def benchmark(assets, work, destination, selected):
    for name, sha in ASSETS.items():
        if digest(assets / name) != sha:
            raise ValueError(f"Unexpected hash for {name}")
    work.mkdir(parents=True)
    cv2.setNumThreads(2)
    clips = {}
    for name, (start, fps) in EXCERPTS.items():
        video = work / (name + ".avi")
        cache = work / (name + ".jsonl")
        clip(assets / (name + ".webm"), video, start, fps)
        bands = save_detections(assets, video, cache)
        clips[name] = {"clip_sha256": digest(video), "cache_sha256": digest(cache), "bands": bands,
                       "start_frame": start, "frames": FRAMES, "source_fps": fps}
    temporal = json.loads(selected.read_text(encoding="utf-8"))["selected"]["weighted"]
    operations = [("rush", mode, i) for mode in ("greedy", "sort") for i in INTERVALS]
    operations += [("rush", mode, 1) for mode in ("byte", "sort-camera", "greedy-temporal", "sort-camera-temporal")]
    operations += [("train", "greedy", 1)]
    samples = defaultdict(list)
    for repeat in range(3):
        random.Random(4400+repeat).shuffle(operations)
        for label, arm, interval in operations:
            command = [sys.executable, "-m", __spec__.name, str(assets), str(work / (label+".avi")),
                       str(destination), str(selected), "--worker", arm, str(interval)]
            result = json.loads(subprocess.check_output(command))
            samples[f"{label}/{arm}/{interval}"].append(result)
    aggregate = {}
    for key, runs in samples.items():
        times = [value for run in runs for value in run["frame_ms"]]
        frames = sum(run["frames"] for run in runs)
        calls = sum(run["detector_calls"] for run in runs)
        stages = Counter()
        for run in runs:
            stages.update(run["stage_totals_ms"])
        aggregate[key] = {"processing_fps": frames / sum(run["run_seconds"] for run in runs),
                          "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
                          "peak_mib": max(run["peak_working_set_bytes"] for run in runs)/2**20,
                          "initialization_ms": float(np.median([r["detector_initialization_ms"] for r in runs])),
                          "frames_per_run": runs[0]["frames"], "calls_per_run": runs[0]["detector_calls"],
                          "stage_ms_per_frame": {k: v/frames for k, v in stages.items() if k != "camera_applied"},
                          "stage_ms_per_call": {k: stages[k]/calls for k in ("preprocess","inference","postprocess")},
                          "motion_counts": runs[0].get("camera_motion_counts"),
                          "track_counts": runs[0]["counts"]}
    write(destination, {"evidence": "genuine recorded video, direct neural inference, no completeness annotations",
                        "assets": ASSETS, "clips": clips, "metrics": aggregate,
                        "repeats": 3, "warmup_frames": 3, "opencv_threads": 2, "opencv": cv2.__version__,
                        "numpy": np.__version__, "python": platform.python_version(),
                        "host": platform.platform(), "cpu": platform.processor()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("assets", "work", "destination", "selection"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        chosen = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["weighted"]
        print(json.dumps(run(args.assets, args.work, args.worker[0], int(args.worker[1]), chosen)))
    else:
        benchmark(args.assets, args.work, args.destination, args.selection)
