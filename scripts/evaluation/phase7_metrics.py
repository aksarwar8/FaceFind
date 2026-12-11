"""KITTI transfer outcomes and paired sequence-level inference."""
from collections import Counter

import numpy as np

from video_tracking.association import iou_matrix
from visual_quality.metrics import probability_metrics
from visual_quality.selective import ranking, risk_coverage


def labels_for_window(raw, start, count):
    rows = [[] for _ in range(count)]
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        index = int(fields[0])-start
        if not 0 <= index < count or fields[2] not in ("Car", "Van", "DontCare"):
            continue
        box = tuple(map(float, fields[6:10]))
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Invalid KITTI annotation box")
        rows[index].append({"id": int(fields[1]), "category": fields[2], "box": box,
                            "truncation": int(fields[3]), "occlusion": int(fields[4])})
    return rows


def outcome(boxes, scores, truth):
    cars = sorted((row for row in truth if row["category"] == "Car" and 0 <= row["occlusion"] <= 2),
                  key=lambda row: row["id"])
    distractors = [row["box"] for row in truth if row["category"] in ("Car", "Van") and row not in cars]
    regions = np.asarray([row["box"] for row in truth if row["category"] == "DontCare"]).reshape(-1, 4)
    targets = [row["box"] for row in cars]
    ious, ignores = iou_matrix(boxes, targets), iou_matrix(boxes, distractors)
    overlap = iou_matrix(targets, targets)
    np.fill_diagonal(overlap, 0.)
    boxes = np.asarray(boxes).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(boxes[:, None, 2:], regions[:, 2:])
                              - np.maximum(boxes[:, None, :2], regions[:, :2])).prod(axis=2)
    ioa = intersection / (boxes[:, 2:]-boxes[:, :2]).prod(axis=1)[:, None]
    labels = np.zeros(len(scores), dtype=int)
    available = set(range(len(cars)))
    duplicates = 0
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        eligible = [j for j in available if ious[i, j] >= .50]
        if eligible:
            j = min(eligible, key=lambda j: (-ious[i, j], j))
            available.remove(j)
            labels[i] = 1
        elif np.any(ious[i] >= .50):
            duplicates += 1
        elif np.any(ignores[i] >= .50) or np.any(ioa[i] > .50):
            labels[i] = -1
    tp = int((labels == 1).sum())
    counts = Counter(frames=1, tp=tp, fp=int((labels == 0).sum()), fn=len(cars)-tp,
                     ignored=int((labels == -1).sum()), duplicates=duplicates)
    for j, car in enumerate(cars):
        strata = [f"occlusion_{car['occlusion']}",
                  "truncated" if car["truncation"] > 0 else "untruncated"]
        if np.any(overlap[j] >= .10):
            strata.append("crowded")
        for name in strata:
            counts[f"{name}_truth"] += 1
            counts[f"{name}_tp"] += int(j not in available)
    return labels, counts


def ratio(top, bottom):
    return float(top / bottom) if bottom else None


def detection_summary(counts):
    tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
    groups = {}
    for name in ("occlusion_0", "occlusion_1", "occlusion_2", "crowded", "truncated", "untruncated"):
        support, hits = counts[name+"_truth"], counts[name+"_tp"]
        groups[name] = {"truth": support, "tp": hits, "recall": ratio(hits, support)}
    return {"counts": {name: counts[name] for name in ("frames", "tp", "fp", "fn", "ignored", "duplicates")},
            "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn),
            "fp_per_frame": ratio(fp, counts["frames"]),
            "duplicates_per_frame": ratio(counts["duplicates"], counts["frames"]),
            "duplicate_fraction": ratio(counts["duplicates"], tp+fp), "groups": groups}


def bootstrap_weights(n, draws=2000):
    if n < 2:
        raise ValueError("Sequence bootstrap requires at least two aligned sequences")
    return np.random.default_rng(7071).multinomial(n, np.full(n, 1/n), size=draws)


def interval(values, alpha=.05):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {"valid_draws": len(finite),
            "ci": np.quantile(finite, [alpha/2, 1-alpha/2]).tolist() if len(finite) else None}


def divide(top, bottom):
    return np.divide(top, bottom, out=np.full(np.shape(top), np.nan, dtype=float), where=bottom != 0)


def detection_deltas(base, other, weights):
    def rates(rows):
        counts = weights @ np.array([[row[name] for name in
                                     ("tp", "fp", "fn", "frames", "crowded_tp", "crowded_truth", "duplicates")]
                                    for row in rows])
        tp, fp, fn, frames, crowded_tp, crowded_truth, duplicates = counts.T
        return {"precision": divide(tp, tp+fp), "recall": divide(tp, tp+fn),
                "fp_per_frame": divide(fp, frames), "crowded_recall": divide(crowded_tp, crowded_truth),
                "duplicates_per_frame": divide(duplicates, frames),
                "duplicate_fraction": divide(duplicates, tp+fp)}
    first, second = rates(base), rates(other)
    return {name: interval(second[name]-first[name]) for name in first}


CALIBRATION = ("raw", "confidence_platt", "learned_platt")


def common_risk(raw, candidate, labels):
    ends_a, hits_a, _ = ranking(raw, labels)
    ends_b, hits_b, _ = ranking(candidate, labels)
    counts, ai, bi = np.intersect1d(ends_a, ends_b, return_indices=True)
    usable = np.flatnonzero((counts/len(labels) >= .90) & (counts/len(labels) <= .905))
    if not len(usable):
        return None
    i = usable[0]
    return {"coverage": float(counts[i]/len(labels)),
            "risk_gain": float((hits_b[bi[i]]-hits_a[ai[i]])/counts[i])}


def calibration_summary(sequences, weights, *, resample_ranks=False):
    data = np.concatenate(sequences)
    nonempty_sequences = sum(bool(len(rows)) for rows in sequences)
    if not len(data):
        return {"support": 0, "sequences_with_emissions": 0, "arms": {}, "contrasts": {}}
    labels = data[:, 0]
    candidates = data[:, 1:]
    metrics = {}
    for i, name in enumerate(CALIBRATION):
        scores = candidates[:, i]
        metrics[name] = probability_metrics(scores, labels)
        metrics[name]["bins"] = probability_metrics(scores, labels, curves=True)["bins"]
        metrics[name]["risk90"] = risk_coverage(scores, labels, (.90,))["points"][0]
    briers = np.asarray([np.square(rows[:, 1:]-rows[:, :1]).sum(axis=0) for rows in sequences])
    denominators = weights @ np.array(list(map(len, sequences)))
    contrasts = {}
    for i, name in enumerate(CALIBRATION[1:], start=1):
        other, base = metrics[name], metrics["raw"]
        contrasts[name] = {"brier_gain": base["brier"]-other["brier"],
                           "brier_ci95": interval(divide(weights @ (briers[:, 0]-briers[:, i]), denominators)),
                           "auc_gain": (other["roc_auc"]-base["roc_auc"] if base["roc_auc"] is not None else None),
                           "matched_risk": common_risk(candidates[:, 0], candidates[:, i], labels)}
    if resample_ranks:
        auc_draws = np.full((len(weights), 2), np.nan)
        risk_draws = np.full((len(weights), 2), np.nan)
        for j, draw in enumerate(weights):
            sample = np.concatenate([sequences[i] for i in np.repeat(np.arange(len(draw)), draw)])
            if not len(sample):
                continue
            y, p = sample[:, 0], sample[:, 1:]
            base_auc = probability_metrics(p[:, 0], y)["roc_auc"]
            for i in (1, 2):
                auc = probability_metrics(p[:, i], y)["roc_auc"]
                if base_auc is not None:
                    auc_draws[j, i-1] = auc-base_auc
                risk = common_risk(p[:, 0], p[:, i], y)
                if risk is not None:
                    risk_draws[j, i-1] = risk["risk_gain"]
        for i, name in enumerate(CALIBRATION[1:]):
            contrasts[name].update(auc_ci95=interval(auc_draws[:, i]), risk_ci95=interval(risk_draws[:, i]))
    return {"support": len(data), "sequences_with_emissions": nonempty_sequences,
            "arms": metrics, "contrasts": contrasts}
