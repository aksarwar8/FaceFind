"""Protocol-specific scoring for Phase 2. No application model changes."""
from collections import Counter
import random

import numpy as np

from .compare_widerface_detectors import ANNOTATION_FILE, DEFAULT_MANIFEST, load_fixed_manifest
from .phase1_common import EVAL, sha256


BUCKETS = ("le_20_px", "gt_20_to_40_px", "gt_40_px")


def cohorts():
    """Return deterministic historic development and path-screened holdout orders."""
    _, _, legacy = load_fixed_manifest(DEFAULT_MANIFEST, limit=500)
    original = [key for key, _ in legacy]
    labels = annotations()
    logs = sorted(EVAL.glob("yolov8n*/**/*.jsonl"))
    if len(logs) < 4:
        raise ValueError("Previously observed WIDER FACE logs are missing")
    import json
    exposed = set(original)
    for log in logs:
        with log.open(encoding="utf-8-sig") as file:
            exposed.update(row["image"].replace("\\", "/") for row in map(json.loads, file)
                           if "image" in row)
    eligible = sorted(key for key, boxes in labels.items() if len(boxes) >= 2 and key not in exposed)
    return {"development": original[:24], "holdout": random.Random(926).sample(eligible, 64)}, labels, {
        "screened_historical_paths": len(exposed), "eligible_heldout_pool": len(eligible),
        "historical_log_count": len(logs), "annotation_sha256": sha256(ANNOTATION_FILE)}


def annotations():
    # Copy the historical positive-area rule and preserve the additional
    # annotation attributes for failure diagnostics.
    lines = iter(ANNOTATION_FILE.read_text(encoding="utf-8").splitlines())
    data = {}
    for key in lines:
        if not key.strip():
            continue
        data[key.strip()] = []
        for _ in range(int(next(lines))):
            row = list(map(float, next(lines).split()))
            x, y, w, h = row[:4]
            if w > 0 and h > 0:
                data[key.strip()].append(([x, y, x+w, y+h], int(row[8])))
    return data


def ranked_matches(truth, predictions, cutoff):
    """Confidence-ordered, one-to-one XYWH-to-XYXY matching; stable ties."""
    order = sorted(range(len(predictions)), key=lambda n: -predictions[n]["confidence"])
    if not len(truth):
        return [(index, None, False) for index in order], set()
    gt = np.asarray(truth, dtype=np.float64).reshape(-1, 4)
    open_ = np.ones(len(gt), dtype=bool)
    results = []
    for i in order:
        x, y, w, h = predictions[i]["bbox"]
        right, bottom = x+w, y+h
        overlap = np.maximum(0, np.minimum(right, gt[:, 2]) - np.maximum(x, gt[:, 0]))
        overlap *= np.maximum(0, np.minimum(bottom, gt[:, 3]) - np.maximum(y, gt[:, 1]))
        union = w*h + (gt[:, 2]-gt[:, 0])*(gt[:, 3]-gt[:, 1]) - overlap
        iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
        best = int(np.argmax(np.where(open_, iou, -1)))
        if open_[best] and iou[best] >= cutoff:
            open_[best] = False
            results.append((i, best, False))
        else:
            results.append((i, None, bool(np.any((~open_) & (iou >= cutoff)))))
    return results, set(np.flatnonzero(open_).tolist())


def buckets(labels, missed):
    sizes = Counter()
    for i in missed:
        h = labels[i][3] - labels[i][1]
        sizes[BUCKETS[0 if h <= 20 else (1 if h <= 40 else 2)]] += 1
    return [sizes[key] for key in BUCKETS]


def ap_at_floor(events, gt_count):
    if not events or not gt_count:
        return 0.0, []
    order = sorted(events, key=lambda row: -row[0])
    tp = np.cumsum([good for _, good in order])
    steps = np.arange(1, len(order)+1)
    recalls = tp / gt_count
    precision = tp / steps
    ap = np.sum(np.diff(np.r_[0, recalls]) * np.maximum.accumulate(precision[::-1])[::-1])
    # PR points at score ties rather than displaying a fictitious ordering
    # threshold between predictions that share the same score.
    curve = [[float(recalls[i]), float(precision[i])] for i in range(len(order))
             if i == len(order)-1 or order[i][0] != order[i+1][0]]
    return float(ap), curve


def paired_recall_delta(a, b):
    baseline = np.asarray(a, dtype=float)
    variant = np.asarray(b, dtype=float)
    if not np.array_equal(baseline[:, 1], variant[:, 1]):
        raise ValueError("Unpaired annotation denominators")
    rows = np.random.default_rng(926).integers(0, len(a), (2000, len(a)))
    gt = baseline[:, 1]
    den = gt[rows].sum(axis=1)
    num = (variant[:, 0]-baseline[:, 0])[rows].sum(axis=1)
    return np.percentile(num[den > 0] / den[den > 0], [2.5, 97.5]).tolist()


def failure_masks(labels, width, height, tiles):
    masks = {name: [] for name in ("small", "crowd20", "closeup40pct", "occluded", "border2px",
                                   "aspect_ge_1_8", "tile_seam_640_25")}
    for i, (box, occlusion) in enumerate(labels):
        x1, y1, x2, y2 = box
        checks = (y2-y1 <= 20, len(labels) >= 20, y2-y1 >= .4*height, occlusion in (1, 2),
                  min(x1, y1, width-x2, height-y2) <= 2,
                  max(width, height) / min(width, height) >= 1.8,
                  any(((x1 < x < x2 or x1 < x+w < x2) and min(y2, y+h) > max(y1, y))
                      or ((y1 < y < y2 or y1 < y+h < y2) and min(x2, x+w) > max(x1, x))
                      for x, y, w, h in tiles if (x, y, w, h) != (0, 0, width, height)))
        for name, condition in zip(masks, checks):
            if condition:
                masks[name].append(i)
    return masks
