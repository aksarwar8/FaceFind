"""Compare Phase 4 trackers, motion and temporal policies on controlled cohorts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from video_tracking.association import assign, iou_matrix
from video_tracking.bytetrack import ByteTrack
from video_tracking.motion import CameraMotion
from video_tracking.temporal import TemporalConfig
from video_tracking.tracker import Tracker, TrackerConfig
from video_tracking.video import VideoReader
from .benchmark_phase3 import digest, read, samples, write
from .phase3_metrics import SequenceMetrics, summary
from .phase4_classes import evaluate
from .phase4_motion_fixtures import SCENARIOS, frames
from .phase4_trackeval import metrics_from_checkout, official_summary, sequence_data


MODES = ("greedy", "hungarian", "sort", "two_stage", "byte", "sort-camera")


class DiagnosticTracker(Tracker):
    def _observe(self, time, detections, high):
        self.priors = {row.track_id: row.box for row in self.tracks}
        super()._observe(time, detections, high)


class TrackingTrial:
    def __init__(self, mode, cfg):
        self.tracker = ByteTrack(cfg, 25) if mode == "byte" else DiagnosticTracker(cfg)
        self.metrics = SequenceMetrics()
        self.truth = []
        self.predictions = []
        self.before_association = []
        self.previous_matches = {}

    def step(self, time, truth, detections, transform=None):
        if isinstance(self.tracker, DiagnosticTracker):
            outputs = self.tracker.step(time, detections, camera_transform=transform)
            for gt_id, box in truth.items():
                prior = self.tracker.priors.get(self.previous_matches.get(gt_id))
                if prior is not None:
                    self.before_association.append(float(iou_matrix([box], [prior])[0, 0]))
        else:
            outputs = self.tracker.step(time, detections)
        self.metrics.frame(truth, outputs, detections)
        prediction = {row.track_id: row.box for row in outputs}
        self.truth.append(truth)
        self.predictions.append(prediction)
        pairs, _, _ = assign(iou_matrix(list(truth.values()), list(prediction.values())), .5)
        self.previous_matches = {list(truth)[i]: list(prediction)[j] for i, j in pairs}

    def evaluate(self, occlusions=()):
        return self.metrics.totals(occlusions), sequence_data(self.truth, self.predictions)


def pooled(trials, metrics):
    counts = Counter()
    sequences = []
    for trial, occlusions in trials:
        totals, data = trial.evaluate(occlusions)
        counts.update(totals)
        sequences.append(data)
    priors = [value for trial, _ in trials for value in trial.before_association]
    return {"internal": summary(counts), "trackeval": official_summary(metrics, sequences),
            "prior_matched_previous_iou": float(np.mean(priors)) if priors else None,
            "prior_matched_previous_count": len(priors)}


def phase3(folder, selection, metrics):
    configs = read(selection)["configs"]
    corpus = samples(folder, "holdout")
    result = {}
    for modality, sample in corpus.items():
        arms = defaultdict(list)
        strata = defaultdict(list)
        reasons = Counter()
        elapsed = 0.
        for case, times, observations in sample:
            camera = case.label.endswith("-camera")
            transforms = [None] * len(times)
            if modality == "video" and camera:
                estimator = CameraMotion()
                with VideoReader(folder / (case.label + ".avi")) as video:
                    for frame, detections in zip(video, observations, strict=True):
                        start = perf_counter_ns()
                        estimate = estimator.step(frame.image, [d.box for d in detections])
                        elapsed += (perf_counter_ns() - start)/1e6
                        transforms[frame.index] = estimate.matrix
                        reasons[estimate.reason] += 1
            for mode in MODES:
                if mode == "sort-camera" and (not camera or modality != "video"):
                    continue
                cfg = TrackerConfig(**configs["sort" if mode == "sort-camera" else
                                              "greedy" if mode == "byte" else mode])
                trial = TrackingTrial(mode, cfg)
                for t, truth, detections, matrix in zip(times, case.truth, observations, transforms, strict=True):
                    trial.step(t, truth, detections, matrix if mode == "sort-camera" else None)
                if mode != "sort-camera":
                    arms[mode].append((trial, case.occlusions))
                if camera:
                    strata[mode].append((trial, case.occlusions))
        result[modality] = {"all": {k: pooled(v, metrics) for k, v in arms.items()},
                            "abrupt": {k: pooled(v, metrics) for k, v in strata.items()},
                            "camera_estimates": dict(reasons), "camera_ms": elapsed}
    return result


def controlled(seeds, metrics):
    output = {}
    for scenario in SCENARIOS:
        counts = Counter()
        errors, milliseconds, actual, apparent = [], [], [], []
        modes = ("greedy", "sort", "sort-camera")
        arms = {mode: [] for mode in modes}
        for seed in seeds:
            trials = {mode: TrackingTrial(mode, TrackerConfig(mode=mode.split("-")[0])) for mode in modes}
            estimator = CameraMotion()
            prior_world, prior_box = {}, {}
            for index, (image, truth, world, detections, transform, cut) in enumerate(frames(seed, scenario)):
                start = perf_counter_ns()
                estimate = estimator.step(image, [d.box for d in detections])
                milliseconds.append((perf_counter_ns() - start)/1e6)
                counts[estimate.reason] += 1
                if estimate.matrix is not None and not cut:
                    anchors = np.array([[0, 0, 1], [360, 0, 1], [0, 216, 1], [360, 216, 1]])
                    errors.append(float(np.linalg.norm(anchors @ (estimate.matrix-transform).T, axis=1).mean()))
                if cut:
                    counts["cut_applied"] += int(estimate.matrix is not None)
                for key in world.keys() & prior_world.keys():
                    actual.append(float(np.linalg.norm(np.subtract(world[key][:2], prior_world[key][:2]))))
                    a, b = np.array(truth[key]).reshape(2, 2), np.array(prior_box[key]).reshape(2, 2)
                    apparent.append(float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0))))
                prior_world, prior_box = world, truth
                for mode, trial in trials.items():
                    trial.step(index/25, truth, detections, estimate.matrix if mode == "sort-camera" else None)
            for mode, trial in trials.items():
                arms[mode].append((trial, ()))
        output[scenario] = {"estimate_counts": dict(counts),
                            "failure_rate": 1 - counts["applied"] / (len(milliseconds) - len(seeds)),
                            "corner_error_median_px": float(np.median(errors)) if errors else None,
                            "corner_error_p95_px": float(np.percentile(errors, 95)) if errors else None,
                            "mean_ms": float(np.mean(milliseconds)),
                            "actual_step_mean_px": float(np.mean(actual)), "apparent_step_mean_px": float(np.mean(apparent)),
                            "tracking": {mode: pooled(trials, metrics) for mode, trials in arms.items()}}
    return output


def main(args):
    cv2.setNumThreads(2)
    metrics = metrics_from_checkout(args.trackeval)
    selected = read(args.temporal)
    classification = {name: evaluate(TemporalConfig(**config), (810, 811, 812))
                      for name, config in selected["selected"].items()}
    write(args.destination, {"phase3_manifest_sha256": digest(args.clips / "manifest.json"),
                             "class_selection_sha256": digest(args.temporal),
                             "phase3_replay": phase3(args.clips, args.phase3_selection, metrics),
                             "camera_development": controlled((410, 411), metrics),
                             "camera_holdout": controlled((810, 811, 812), metrics),
                             "classification_holdout": classification})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for path in ("clips", "phase3_selection", "temporal", "trackeval", "destination"):
        parser.add_argument(path, type=Path)
    main(parser.parse_args())
