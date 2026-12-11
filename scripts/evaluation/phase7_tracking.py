"""Run existing online tracking arms and pinned KITTI/TrackEval scoring."""
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import ModuleType
import sys

import numpy as np

from scripts.evaluation.phase4_trackeval import _LegacyNumpy, metrics_from_checkout
from scripts.evaluation.phase7_metrics import divide, interval
from video_tracking.motion import CameraMotion
from video_tracking.tracker import Tracker, TrackerConfig


ARMS = {
    "greedy": ("greedy", 1, False),
    "sort": ("sort", 1, False),
    "two_stage": ("two_stage", 1, False),
    "sort_camera": ("sort", 1, True),
    "greedy_2": ("greedy", 2, False),
    "greedy_3": ("greedy", 3, False),
}
PRIMARY = ("sort", "two_stage", "greedy_2", "greedy_3")
FIELDS = {"HOTA": ("HOTA", "DetA", "AssA", "LocA"), "CLEAR": ("MOTA", "IDSW", "Frag"),
          "Identity": ("IDF1",)}


def build_tracker(arm):
    mode, repeat, camera = ARMS[arm]
    return Tracker(TrackerConfig(mode=mode, high_score=.35, low_score=.10)), repeat, camera


def live_step(tracker, camera, index, image, detections, prior):
    estimate = camera.step(image, prior if detections is None else [det.box for det in detections]) if camera else None
    outputs = tracker.step(index/10, detections, camera_transform=estimate.matrix if estimate else None)
    return outputs, estimate


def replay(rows, detections, arm):
    tracker, repeat, camera = build_tracker(arm)
    outputs = []
    for i, (row, dets) in enumerate(zip(rows, detections, strict=True)):
        transform = row["motion"]["matrix"]
        tracks = tracker.step(i/10, dets if i % repeat == 0 else None,
                              camera_transform=np.asarray(transform) if camera and transform is not None else None)
        outputs.append({track.track_id: track.box for track in tracks})
    return outputs


def evaluator(checkout):
    metrics = metrics_from_checkout(checkout)
    package = ModuleType("_facefind_trackeval.datasets")
    package.__path__ = [str(Path(checkout).resolve()/"trackeval"/"datasets")]
    sys.modules[package.__name__] = package
    module = import_module(package.__name__+".kitti_2d_box")
    # The Phase 4 checkout predates the removal of NumPy scalar aliases.
    legacy = _LegacyNumpy()
    legacy.bool = bool
    module.np = legacy
    dataset = object.__new__(module.Kitti2DBox)
    dataset.class_name_to_class_id = {"car": 1, "van": 2}
    dataset.max_occlusion, dataset.max_truncation, dataset.min_height = 2, 0, 25
    return dataset, metrics


def sequence_scores(dataset, metrics, sequence, annotations, outputs):
    raw = {key: [] for key in ("gt_ids", "gt_dets", "gt_classes", "gt_extras", "gt_crowd_ignore_regions",
                                "tracker_ids", "tracker_dets", "tracker_classes", "tracker_confidences",
                                "similarity_scores")}
    codes = {"Car": 1, "Van": 2}
    for frame, tracks in zip(annotations, outputs, strict=True):
        gt = [row for row in frame if row["category"] in codes and row["id"] >= 0]
        boxes = np.asarray([row["box"] for row in gt], dtype=float).reshape(-1, 4)
        predictions = np.asarray(list(tracks.values()), dtype=float).reshape(-1, 4)
        raw["gt_ids"].append(np.asarray([row["id"] for row in gt], dtype=int))
        raw["gt_dets"].append(boxes)
        raw["gt_classes"].append(np.asarray([codes[row["category"]] for row in gt], dtype=int))
        raw["gt_extras"].append({name: np.asarray([row[name] for row in gt], dtype=int)
                                 for name in ("occlusion", "truncation")})
        raw["gt_crowd_ignore_regions"].append(np.asarray([row["box"] for row in frame
                                                          if row["category"] == "DontCare"]).reshape(-1, 4))
        raw["tracker_ids"].append(np.asarray(list(tracks), dtype=int))
        raw["tracker_dets"].append(predictions)
        raw["tracker_classes"].append(np.ones(len(tracks), dtype=int))
        raw["tracker_confidences"].append(np.ones(len(tracks)))
        raw["similarity_scores"].append(dataset._calculate_similarities(boxes, predictions))
    data = dataset.get_preprocessed_seq_data({**raw, "seq": sequence, "num_timesteps": len(outputs)}, "car")
    return {"metrics": {name: metric.eval_sequence(data) for name, metric in metrics.items()},
            "support": {key: int(data[key]) for key in ("num_gt_dets", "num_tracker_dets",
                                                       "num_gt_ids", "num_tracker_ids")}}


def pooled(metrics, rows):
    scores = {}
    support = Counter()
    for row in rows:
        support.update(row["support"])
    for name, metric in metrics.items():
        combined = metric.combine_sequences({str(i): row["metrics"][name] for i, row in enumerate(rows)})
        scores.update({field: float(np.mean(combined[field])) for field in FIELDS[name]})
    for field in ("HOTA", "DetA", "AssA", "LocA", "IDF1", "MOTA"):
        if not support["num_gt_dets"]:
            scores[field] = None
    return {"support": dict(support), **scores}


def resampled_tracking(rows, weights):
    identity, clear = (weights @ np.asarray([[row["metrics"][metric][field] for field in fields]
                                            for row in rows]) for metric, fields in (
        ("Identity", ("IDTP", "IDFP", "IDFN")),
        ("CLEAR", ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW"))))
    itp, ifp, ifn = identity.T
    ctp, cfn, cfp, switches = clear.T
    hota = [row["metrics"]["HOTA"] for row in rows]
    tp, fp, fn = (weights @ np.asarray([row[field] for row in hota])
                  for field in ("HOTA_TP", "HOTA_FP", "HOTA_FN"))
    association_sum = weights @ np.asarray([row["AssA"]*row["HOTA_TP"] for row in hota])
    deta = tp/np.maximum(1, tp+fp+fn)
    assa = association_sum/np.maximum(1, tp)
    observed_truth = ctp+cfn > 0
    return {"IDF1": np.where(itp+ifn > 0, divide(2*itp, 2*itp+ifp+ifn), np.nan),
            "MOTA": divide(ctp-cfp-switches, ctp+cfn), "IDSW_per_sequence": switches/weights.sum(axis=1),
            "HOTA": np.where(observed_truth, np.sqrt(deta*assa).mean(axis=1), np.nan)}


def summarize(metrics, rows, metadata, weights):
    baseline = resampled_tracking(rows["greedy"], weights)
    result = {}
    for arm, values in rows.items():
        stats = pooled(metrics, values)
        stats["per_sequence"] = {meta["sequence"]: pooled(metrics, [row])
                                 for meta, row in zip(metadata, values, strict=True)}
        stats["motion_strata"] = {}
        for group in ("moving", "stationary", "mixed"):
            subset = [row for row, meta in zip(values, metadata, strict=True) if meta["motion"] == group]
            stats["motion_strata"][group] = {"sequences": len(subset),
                                              "metrics": pooled(metrics, subset) if subset else None}
        if arm != "greedy":
            samples = resampled_tracking(values, weights)
            stats["paired_vs_greedy"] = {field: interval(samples[field]-baseline[field]) for field in baseline}
            if arm in PRIMARY:
                stats["IDF1_simultaneous"] = interval(samples["IDF1"]-baseline["IDF1"], .05/len(PRIMARY))
        result[arm] = stats
    return result
