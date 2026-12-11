"""Replay historical Phase 5 correctness and prepare a bounded visual audit."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
from zipfile import ZipFile

import cv2
import numpy as np

from object_postprocessing.evaluation import evaluate_image
from object_postprocessing.evaluation import summarize
from object_postprocessing.suppression import Config
from scripts.evaluation.phase5_data import CHECKPOINT_HASH
from scripts.evaluation.phase6_data import get_truth
from scripts.evaluation.phase6_study import digest, emissions, read
from video_tracking.neural import COCO, NanoDet
from video_tracking.video import Frame
from visual_quality.artifacts import save_json
from visual_quality.dataset import CLASSES, read_source, stable_seed


def run(root):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    source = {row["source"]: row for row in manifest["sources"]}
    with ZipFile(root/"annotations.zip") as z:
        coco = json.loads(z.read("annotations/instances_val2017.json"))
    names = {a["id"]: a["name"] for a in coco["categories"]}
    annotations = defaultdict(list)
    for row in coco["annotations"]:
        if row["image_id"] in source:
            annotations[row["image_id"]].append(row)
    outside = {
        sid: [r for r in get_truth(rows, names, source[sid]["width"], source[sid]["height"])
              if r["class"] not in CLASSES]
        for sid, rows in annotations.items()
    }
    bins = defaultdict(Counter)
    bands = defaultdict(lambda: defaultdict(Counter))
    examples = defaultdict(list)
    with (root/"test.jsonl").open(encoding="utf-8") as file:
        next(file)
        for line in file:
            row = json.loads(line)
            family = "genuine" if row["kind"] == "original" else "synthetic"
            detections = [{"box": d["box"], "class": d["class"], "score": d["features"]["confidence"]}
                          for d in row["detections"]]
            evaluated = evaluate_image(detections, row["truth"], {}, outside.get(row["source"], []))
            if ([(d["correct"], d["annotation_id"]) for d in evaluated["outcomes"]] !=
                    [(d["correct"], d["annotation_id"]) for d in row["detections"]]
                    or evaluated["missed"] != row["missed"]):
                raise ValueError("Phase 5 historical replay mismatch")
            bins[family].update({"images": 1, "emitted": len(detections), "missed": len(row["missed"]),
                                 "annotated": len(row["truth"])})
            for i, det in enumerate(evaluated["outcomes"]):
                bins[family][det["error"]] += 1
                name = next((str(x) for x in (.15,.20,.30,.50,.70) if det["score"] < x), "1.0")
                bands[family][name]["emitted"] += 1
                bands[family][name]["correct"] += det["correct"]
                if family == "genuine" and det["error"].startswith("residual"):
                    examples[det["error"]].append({**det, "source": row["source"], "order": i})
    sample = []
    used = set()
    for name in ("residual_high_score", "residual_low_score"):
        order = sorted(examples[name], key=lambda r: stable_seed(6062, r["source"], r["order"]))
        for row in order:
            if row["source"] not in used:
                row["example"] = len(sample)+1
                sample.append(row)
                used.add(row["source"])
            if sum(item["error"] == name for item in sample) == 12:
                break
    return {"historical_matching_reproduced": True, "counts": bins, "confidence_bins_upper_exclusive": bands,
            "review_sample": sample}, source


def contact_sheet(root, sample, source, path):
    sheet = np.full((int(np.ceil(len(sample)/4))*180, 4*250, 3), 245, np.uint8)
    for i, row in enumerate(sample):
        image = read_source(root/"originals"/source[row["source"]]["file_name"])
        x, y, right, bottom = row["box"]
        dx, dy = (right-x)*.5+10, (bottom-y)*.5+10
        x0, y0 = max(0, int(x-dx)), max(0, int(y-dy))
        crop = image[y0:min(image.shape[0], int(bottom+dy)+1), x0:min(image.shape[1], int(right+dx)+1)].copy()
        cv2.rectangle(crop, (round(x-x0), round(y-y0)), (round(right-x0), round(bottom-y0)), (0,255,0), 2)
        scale = min(235/crop.shape[1], 145/crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1]*scale)), max(1, int(crop.shape[0]*scale))))
        top, left = i//4*180, i%4*250
        h, w = crop.shape[:2]
        sheet[top+2:top+2+h, left+4:left+4+w] = crop
        cv2.putText(sheet, f"{row['example']:02d} {row['class']} {row['score']:.2f}",
                    (left+4, top+166), cv2.FONT_HERSHEY_SIMPLEX, .45, (20,20,20), 1)
    ok, data = cv2.imencode(".png", sheet)
    if not ok:
        raise ValueError("Audit sheet encoding failed")
    with path.open("xb") as stream:
        stream.write(data.tobytes())


def projection(root, checkpoint):
    if digest(checkpoint) != CHECKPOINT_HASH:
        raise ValueError("Incorrect NanoDet checkpoint")
    cv2.setNumThreads(1)
    detector = NanoDet(checkpoint, classes=CLASSES)
    labels = np.array(detector.labels)
    past = {}
    with (root/"test.jsonl").open(encoding="utf-8") as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "original":
                past[row["source"]] = row
    baseline, gated = [], []
    projection_changes, total = 0, 0
    for source in read(root/"manifest.json")["sources"]:
        if source["split"] != "test":
            continue
        image = read_source(root/"originals"/source["file_name"])
        blob, mapping = detector.preprocess(Frame(0, 0., "still", image))
        boxes, scores = detector.decode_candidates(detector.infer_heads(blob), mapping, full_scores=True)
        allowed = scores[:, detector.class_ids]
        restricted = labels[allowed.argmax(axis=1)]
        whole = np.asarray(COCO)[np.where(np.isfinite(scores), scores, -1.).argmax(axis=1)]
        same = restricted == whole
        projection_changes += int((~same).sum())
        total += len(boxes)
        a = emissions(boxes, allowed.max(axis=1), restricted, Config("native"))
        historical = past[source["source"]]["detections"]
        if ([(d["class"], d["score"]) for d in a] !=
                [(d["class"], d["features"]["confidence"]) for d in historical]
                or not np.allclose([d["box"] for d in a], [d["box"] for d in historical], atol=1e-6, rtol=0)):
            raise ValueError("Historical original detections did not replay")
        b = emissions(boxes, allowed.max(axis=1), restricted, Config("native"), gate=same)
        baseline.append(evaluate_image(a, source["truth"], {}))
        gated.append(evaluate_image(b, source["truth"], {}))
    return {"original_detector_emissions_reproduced": True, "pre_nms_candidates": total,
            "head_winner_outside_allowlist": projection_changes,
            "historical": summarize(baseline), "full_head_gate_diagnostic": summarize(gated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Run the historical-original projection diagnostic")
    args = parser.parse_args()
    if args.checkpoint:
        save_json(args.output, projection(args.phase5, args.checkpoint))
        return
    audit, source = run(args.phase5)
    save_json(args.output, audit)
    if args.sheet:
        contact_sheet(args.phase5, audit["review_sample"], source, args.sheet)


if __name__ == "__main__":
    main()
