"""Render figures from Phase 4 artifacts and deterministic motion fixtures."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation.phase4_motion_fixtures import frames
from video_tracking.motion import CameraMotion


COLORS = ("#253b56", "#10787a", "#c26543")
DISPLAY = {"greedy": "Greedy IoU", "hungarian": "Hungarian IoU", "sort": "SORT-style",
           "two_stage": "Local high/low", "byte": "ByteTrack", "sort-camera": "SORT + camera"}
INTERVALS = (1, 2, 3, 5, 10)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finish(figure, target):
    figure.savefig(target)
    plt.close(figure)


def comparisons(controlled, destination):
    data = controlled["phase3_replay"]["video"]["all"]
    x = np.arange(len(data))
    fig, axis = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    for i, metric in enumerate(("IDF1", "MOTA", "HOTA")):
        axis.bar(x+.23*(i-1), [r["trackeval"][metric] for r in data.values()], .21,
                 label=metric, color=COLORS[i])
    axis.set(xticks=x, xticklabels=[DISPLAY[name] for name in data], ylim=(0, 1),
             ylabel="TrackEval score", title="Identical detections on 24 held-out procedural clips")
    axis.legend(ncols=3)
    finish(fig, destination / "tracker-metrics.svg")

    data = controlled["camera_holdout"]
    fig, axis = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    labels = [name.replace("_", "\n") for name in data]
    for key, color in zip(("greedy", "sort", "sort-camera"), COLORS):
        axis.plot(labels, [r["tracking"][key]["internal"]["idf1"] for r in data.values()],
                  marker="o", label=DISPLAY[key], color=color)
    axis.set(ylim=(0, 1.03), ylabel="Internal IDF1", title="Controlled camera motion on synthetic frames")
    axis.legend(loc="lower left", ncols=3)
    finish(fig, destination / "camera-before-after.svg")

    data = controlled["classification_holdout"]
    fig, axis = plt.subplots(figsize=(7.3, 4.7), layout="constrained")
    offsets = {"latest": (-44, 9), "uncertain": (12, -9), "majority": (12, -12),
               "weighted": (10, -4), "ema": (12, 5)}
    for name, row in data.items():
        x, y = row["changes_per_second"], row["frame_accuracy"]
        axis.scatter(x, y, color=COLORS[1], s=55)
        axis.annotate(name.title(), (x, y), xytext=offsets[name], textcoords="offset points")
    axis.set(xlabel="Class changes per second", ylabel="Frame class accuracy", ylim=(.57, .87),
             title="Accuracy and stability on synthetic category scores")
    finish(fig, destination / "temporal-accuracy-stability.svg")


def timing_figures(neural, target, baseline, motion_schedule, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for mode, archive, color in zip(("greedy", "sort"), (baseline, motion_schedule), COLORS):
        scores = [archive[str(i)]["video"]["all"]["idf1"] for i in INTERVALS]
        axes[0].plot(INTERVALS, scores, marker="o", color=color, label=DISPLAY[mode])
        counts = [target[f"{mode}/{i}"]["target_recall"] for i in INTERVALS]
        axes[1].plot(INTERVALS, counts, marker="o", color=color, label=DISPLAY[mode])
    for axis, title, ylabel in zip(axes, ("Historical procedural video", "Recorded pilot foreground targets"),
                                  ("IDF1", "Target recall, 12 assessed boxes")):
        axis.set(xticks=INTERVALS, xlabel="Detection interval (frames)", ylabel=ylabel, ylim=(0, 1), title=title)
        axis.legend(loc="lower left")
    finish(fig, destination / "interval-quality.svg")

    row = neural["rush/greedy/1"]
    stages = row["stage_ms_per_frame"]
    keys = ["decode", "preprocess", "inference", "postprocess", "tracker", "analytics"]
    fig, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    axis.barh(keys[::-1], [stages[key] for key in keys[::-1]], color=COLORS[1])
    axis.set(xlabel="Mean milliseconds per frame", title="NanoDet + Greedy on recorded traffic, interval 1")
    finish(fig, destination / "neural-latency.svg")

    fig, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for j, mode in enumerate(("greedy", "sort")):
        fps = [neural[f"rush/{mode}/{i}"]["processing_fps"] for i in INTERVALS]
        scores = [target[f"{mode}/{i}"]["target_recall"] for i in INTERVALS]
        axis.plot(fps, scores, linewidth=0, marker=("o", "x")[j], color=COLORS[j], label=DISPLAY[mode])
        for x, y, interval in zip(fps, scores, INTERVALS):
            axis.annotate(str(interval), (x, y), xytext=(0, 10 if j else -13),
                          textcoords="offset points", ha="center", color=COLORS[j])
    axis.set(xlabel="Direct neural processing FPS, labels are intervals", ylabel="Target recall (12 assessed boxes)",
             ylim=(.65, 1.01), title="Matched recorded-video accuracy and compute pilot")
    axis.legend(loc="lower right")
    finish(fig, destination / "quality-throughput.svg")


def failures(destination):
    fig, axes = plt.subplots(3, 2, figsize=(8, 7.3), layout="constrained")
    for row, (scenario, index, title) in enumerate((
            ("low_texture", 15, "Low texture: no reliable background fit"),
            ("foreground_dominated", 15, "Dominant foreground: fit follows the wrong plane"),
            ("cut", 35, "Scene cut: prior transform rejected"))):
        motion = CameraMotion()
        previous = None
        for i, (image, _, _, detections, _, _) in enumerate(frames(810, scenario)):
            estimate = motion.step(image, [d.box for d in detections])
            if i == index:
                for axis, content in zip(axes[row], (previous, image)):
                    axis.imshow(cv2.cvtColor(content, cv2.COLOR_BGR2RGB))
                    axis.set_axis_off()
                axes[row, 0].set_title(title, loc="left", fontsize=10)
                axes[row, 1].set_title(estimate.reason.replace("_", " "), fontsize=9)
                break
            previous = image
    finish(fig, destination / "camera-failures.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("phase4"))
    parser.add_argument("--phase3", type=Path, default=Path(__file__).with_name("phase3"))
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "facefind-phase4"})
    args.destination.mkdir(parents=True)
    comparisons(read(args.source / "controlled-holdout.json"), args.destination)
    timing_figures(read(args.source / "recorded-timing.json")["metrics"],
                   read(args.source / "recorded-target-results.json")["results"],
                   read(args.phase3 / "holdout.json")["schedule"],
                   read(args.phase3 / "motion-schedule.json")["schedule"], args.destination)
    failures(args.destination)
