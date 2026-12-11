"""Operating metrics and annotation-relative failure attribution."""
from collections import Counter

import numpy as np

from video_tracking.association import iou_matrix
from video_tracking.tracker import Detection
from visual_quality.matching import match


def ratio(a, b):
    return a/b if b else None


def failures(emissions, outcomes, truth, outside):
    ious = iou_matrix([d["box"] for d in emissions], [a["box"] for a in truth])
    other = iou_matrix([d["box"] for d in emissions], [a["box"] for a in outside])
    truth_classes = np.array([a["class"] for a in truth], dtype=object)
    labels = []
    for i, (det, outcome) in enumerate(zip(emissions, outcomes)):
        same = truth_classes == det["class"]
        if outcome["correct"]:
            label = "correct"
        elif (ious[i, same] >= .50).any():
            label = "duplicate"
        elif (ious[i, ~same] >= .50).any():
            label = "wrong_class"
        elif (ious[i, same] >= .10).any():
            label = "localization"
        elif (other[i] >= .50).any():
            label = "outside_allowlist_overlap"
        else:
            label = "residual_low_score" if det["score"] < .30 else "residual_high_score"
        labels.append(label)
    return labels


def evaluate_image(emissions, truth, flags, outside=()):
    detections = [Detection(tuple(row["box"]), row["score"], ((row["class"], row["score"]),))
                  for row in emissions]
    outcomes, missing = match(detections, truth)
    categories = failures(emissions, outcomes, truth, outside)
    return {
        "truth": len(truth), "emitted": len(emissions), "missed": missing,
        "outcomes": [{**outcome, **det, "error": label}
                     for outcome, det, label in zip(outcomes, emissions, categories)],
        "target_flags": flags, "target_class": {str(row["id"]): row["class"] for row in truth},
    }


def micro_pr(rows):
    ranked = [(det["score"], det["correct"]) for row in rows for det in row["outcomes"]]
    total = sum(row["truth"] for row in rows)
    if not ranked or not total:
        return {"precision": [], "recall": []}
    ranked.sort(key=lambda item: -item[0])
    scores, labels = np.asarray(ranked).T
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1])+1, len(labels)]
    tp = np.cumsum(labels)[ends-1]
    return {"precision": (tp/ends).tolist(), "recall": (tp/total).tolist()}


def summarize(rows):
    outcomes = [det for row in rows for det in row["outcomes"]]
    errors = Counter(det["error"] for det in outcomes)
    matched = [det["matched_iou"] for det in outcomes if det["correct"]]
    total = sum(row["truth"] for row in rows)
    result = {"images": len(rows), "truth": total, "emitted": len(outcomes), "correct": len(matched),
              "missed": total-len(matched), "precision": ratio(len(matched), len(outcomes)),
              "recall": ratio(len(matched), total), "f1": ratio(2*len(matched), len(outcomes)+total),
              "fp_per_image": ratio(len(outcomes)-len(matched), len(rows)),
              "duplicate_fraction": ratio(errors["duplicate"], len(outcomes)),
              "duplicates_per_image": ratio(errors["duplicate"], len(rows)),
              "mean_iou": float(np.mean(matched)) if matched else None, "error_counts": dict(errors)}
    flags = ("crowded", "same", "different", "small", "boundary", "dense")
    result["groups"] = {
        name: {"truth": n, "matched": tp, "recall": ratio(tp, n)}
        for name in flags for n, tp in [(
            sum(name in f for row in rows for f in row["target_flags"].values()),
            sum(name in f and int(i) not in row["missed"] for row in rows for i, f in row["target_flags"].items()),
        )]
    }
    result["classes"] = {}
    for name in sorted({a for row in rows for a in row["target_class"].values()} | {d["class"] for d in outcomes}):
        count = sum(name == a for row in rows for a in row["target_class"].values())
        predictions = [d for d in outcomes if d["class"] == name]
        tp = sum(d["correct"] for d in predictions)
        result["classes"][name] = {"truth": count, "emitted": len(predictions), "correct": tp, "missed": count-tp,
                                    "precision": ratio(tp, len(predictions)), "recall": ratio(tp, count),
                                    "f1": ratio(2*tp, count+len(predictions))}
    return result


def official_subset(rows, source_manifest, categories):
    """Run unmodified COCOeval defaults on explicitly selected images and categories."""
    from contextlib import redirect_stdout
    from io import StringIO

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    codes = {cat["name"]: cat["id"] for cat in categories}
    gt = COCO()
    gt.dataset = {"info": {"description": "FaceFind Phase 6 selected COCO2017 validation subset"},
                  "images": [{"id": row["source"], "width": row["width"], "height": row["height"]}
                             for row in source_manifest],
                  "categories": categories,
                  "annotations": [dict(a["coco"]) for row in source_manifest for a in row["truth"]]}
    dt_rows = []
    for row, source in zip(rows, source_manifest, strict=True):
        for det in row["outcomes"]:
            x, y, x2, y2 = det["box"]
            dt_rows.append({"image_id": source["source"], "category_id": codes[det["class"]],
                            "bbox": [x, y, x2-x, y2-y], "score": det["score"]})
    with redirect_stdout(StringIO()):
        gt.createIndex()
        if dt_rows:
            dt = gt.loadRes(dt_rows)
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        metric = COCOeval(gt, dt, "bbox")
        metric.params.imgIds = sorted(row["source"] for row in source_manifest)
        metric.params.catIds = sorted(codes.values())
        metric.evaluate()
        metric.accumulate()
        metric.summarize()
    by_class = {}
    for index, cid in enumerate(metric.params.catIds):
        values = metric.eval["precision"][0, :, index, 0, -1]
        values = values[values >= 0]
        name = next(cat["name"] for cat in categories if cat["id"] == cid)
        by_class[name] = float(values.mean()) if len(values) else None
    return {"ap50": float(metric.stats[1]), "ap50_95": float(metric.stats[0]), "class_ap50": by_class}


def paired_bootstrap(baseline, candidate, draws=2000):
    def tallies(rows):
        result = []
        for row in rows:
            labels = Counter(det["error"] for det in row["outcomes"])
            flags = [int(i) for i, names in row["target_flags"].items() if "crowded" in names]
            result.append([labels["correct"], row["emitted"], row["truth"], labels["duplicate"],
                           len(flags), sum(i not in row["missed"] for i in flags)])
        return np.array(result)

    if len(baseline) < 20 or len(baseline) != len(candidate):
        raise ValueError("Paired source bootstrap requires at least 20 aligned sources")
    take = np.random.default_rng(6061).integers(0, len(baseline), (draws, len(baseline)))
    a, b = (tallies(data)[take].sum(axis=1) for data in (baseline, candidate))
    result = {}
    for name, i, j in (("precision", 0, 1), ("recall", 0, 2), ("duplicate_fraction", 3, 1),
                       ("crowded_recall", 5, 4)):
        shared = (a[:, j] > 0) & (b[:, j] > 0)
        delta = b[shared, i]/b[shared, j] - a[shared, i]/a[shared, j]
        result[name] = {"draws": len(delta), "ci95": np.percentile(delta, (2.5, 97.5)).tolist() if len(delta) else None}
    return result
