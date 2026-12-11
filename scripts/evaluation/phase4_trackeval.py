"""Use official TrackEval metric classes on preprocessed generic-object sequences."""
from importlib import import_module
from pathlib import Path
from types import ModuleType
import subprocess
import sys

import numpy as np

from video_tracking.association import iou_matrix


COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"


class _LegacyNumpy:
    int = int
    float = float

    def __getattr__(self, name):
        return getattr(np, name)


def metrics_from_checkout(checkout):
    root = Path(checkout).resolve()
    command = ["git", "-C", str(root)]
    if subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise ValueError("Unexpected TrackEval commit")
    if subprocess.check_output([*command, "status", "--porcelain", "--", "trackeval"], text=True).strip():
        raise ValueError("TrackEval metric source has local changes")
    # Load only the metric subpackages. The top-level initializers import dataset
    # loaders and plotting libraries that generic preprocessed arrays do not need.
    for name, path in (("_facefind_trackeval", root / "trackeval"),
                       ("_facefind_trackeval.metrics", root / "trackeval" / "metrics")):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    result = {}
    for name in ("HOTA", "CLEAR", "Identity"):
        module = import_module("_facefind_trackeval.metrics." + name.lower())
        module.np = _LegacyNumpy()
        options = {"PRINT_CONFIG": False} if name != "HOTA" else None
        result[name] = getattr(module, name)(options)
    return result


def sequence_data(truth, predictions):
    ids = []
    for sequence in (truth, predictions):
        mapping = {key: i for i, key in enumerate(sorted({key for frame in sequence for key in frame}))}
        ids.append((len(mapping), [np.array([mapping[key] for key in frame], dtype=int)
                                  for frame in sequence]))
    gt, tracker = ids
    return {"gt_ids": gt[1], "tracker_ids": tracker[1], "num_gt_ids": gt[0],
            "num_tracker_ids": tracker[0], "num_gt_dets": sum(map(len, truth)),
            "num_tracker_dets": sum(map(len, predictions)), "num_timesteps": len(truth),
            "similarity_scores": [iou_matrix(list(a.values()), list(b.values()))
                                  for a, b in zip(truth, predictions, strict=True)]}


def official_summary(metrics, sequences):
    result = {}
    for name, metric in metrics.items():
        scores = {str(i): metric.eval_sequence(data) for i, data in enumerate(sequences)}
        pooled = metric.combine_sequences(scores)
        fields = {"HOTA": ("HOTA", "DetA", "AssA", "LocA"), "CLEAR": ("MOTA", "IDSW", "Frag"),
                  "Identity": ("IDF1",)}
        result.update({field: float(np.mean(pooled[field])) for field in fields[name]})
    return result
