"""Class-aware emitted correctness and a separate class-agnostic diagnostic."""
import numpy as np

from video_tracking.association import iou_matrix


def top_class(detection):
    return max(detection.class_scores, key=lambda entry: entry[1])[0] if detection.class_scores else None


def match(detections, truth):
    """Match XYXY boxes with the frozen .50 IoU and stable annotation tie break."""
    truth = sorted(truth, key=lambda item: item["id"])
    classes = [top_class(det) for det in detections]
    ious = iou_matrix([det.box for det in detections], [row["box"] for row in truth])
    order = sorted(range(len(detections)), key=lambda i: -detections[i].score)

    def assign(class_aware):
        pairs = {}
        available = set(range(len(truth)))
        for i in order:
            candidates = [j for j in available if ious[i, j] >= .50 and
                          (not class_aware or classes[i] == truth[j]["class"])]
            if candidates:
                j = min(candidates, key=lambda j: (-ious[i, j], j))
                pairs[i] = j
                available.remove(j)
        return pairs, available

    pairs, missed = assign(True)
    localized, _ = assign(False)
    predictions = []
    for i, name in enumerate(classes):
        j = localized.get(i)
        predictions.append({
            "class": name, "correct": int(i in pairs),
            "annotation_id": truth[pairs[i]]["id"] if i in pairs else None,
            "matched_iou": float(ious[i, pairs[i]]) if i in pairs else None,
            "best_iou": float(np.max(ious[i], initial=0)),
            "localized_class_correct": int(name == truth[j]["class"]) if j is not None else None,
        })
    return predictions, [truth[j]["id"] for j in sorted(missed)]
