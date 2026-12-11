"""Freeze a source-disjoint crowded COCO subset and cache NanoDet candidates."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.evaluation.phase5_data import CHECKPOINT_HASH
from video_tracking.association import iou_matrix
from video_tracking.neural import COCO, NanoDet
from video_tracking.video import Frame
from visual_quality.artifacts import save_json
from visual_quality.dataset import CLASSES as PHASE5_CLASSES
from visual_quality.dataset import ROOT, _perceptual_hash, read_source, stable_seed, verify_isolation

STRATA = ("same", "different", "dense", "sparse")
BUDGET = 40 * 2**20
CLASSES = (*PHASE5_CLASSES, "chair", "dining table", "bowl", "cup", "sink", "truck", "train",
           "bicycle", "airplane", "bench", "couch", "bird", "horse", "sports ball")


def get_truth(annotations, names, width, height):
    result = []
    for a in annotations:
        x, y, w, h = a["bbox"]
        box = [max(x, 0), max(y, 0), min(x+w, width), min(y+h, height)]
        if box[2] > box[0] and box[3] > box[1]:
            result.append({"id": a["id"], "class": names[a["category_id"]], "box": box,
                           "coco": {key: a[key] for key in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}})
    return sorted(result, key=lambda row: row["id"])


def overlap_flags(truth):
    iou = iou_matrix([a["box"] for a in truth], [a["box"] for a in truth])
    np.fill_diagonal(iou, 0)
    names = np.array([a["class"] for a in truth], dtype=object)
    same = names[:, None] == names
    return (iou >= .10) & same, (iou >= .10) & ~same


def eligible(coco, prior):
    excluded = {row["source"] for row in prior}
    names = {a["id"]: a["name"] for a in coco["categories"]}
    licenses = {a["id"]: a for a in coco["licenses"]}
    annotations = defaultdict(list)
    for a in coco["annotations"]:
        annotations[a["image_id"]].append(a)
    pools = defaultdict(list)
    for source in coco["images"]:
        identifier = source["id"]
        if identifier in excluded or source["license"] not in (4, 5):
            continue
        all_truth = get_truth(annotations[identifier], names, source["width"], source["height"])
        if any(a["class"] == "person" or (a["class"] in CLASSES and a["coco"]["iscrowd"]) for a in all_truth):
            continue
        truth = [a for a in all_truth if a["class"] in CLASSES]
        if not truth:
            continue
        same, different = overlap_flags(truth)
        stratum = "same" if same.any() else "different" if different.any() else "dense" if len(truth) >= 3 else "sparse"
        pools[stratum].append({**source, "source": identifier, "stratum": stratum,
                               "truth": truth, "license_terms": licenses[source["license"]]})
    return {k: sorted(v, key=lambda row: (stable_seed(6060, k, row["source"]), row["source"])) for k, v in pools.items()}


def check_disjoint(prior, sources):
    verify_isolation(sources)
    ids = {row["source"] for row in prior}
    hashes = {row["sha256"] for row in prior}
    phashes = [row["phash"] for row in prior]
    for row in sources:
        if row["source"] in ids or row["sha256"] in hashes or any(
            (row["phash"] ^ value).bit_count() <= 6 for value in phashes
        ):
            raise ValueError("Duplicate or perceptually close source in study split")
        ids.add(row["source"])
        hashes.add(row["sha256"])
        phashes.append(row["phash"])


def acquire(archive, phase5, root):
    with ZipFile(archive) as z:
        payload = z.read("annotations/instances_val2017.json")
    coco = json.loads(payload)
    prior = phase5["sources"]
    pools = eligible(coco, prior)
    images = root / "originals"
    images.mkdir(parents=True, exist_ok=True)
    accepted, excluded = [], []
    transferred = 0
    lock = Lock()

    def obtain(row):
        nonlocal transferred
        path = images / row["file_name"]
        if not path.exists():
            with urlopen(f"{ROOT}/val2017/{row['file_name']}", timeout=25) as response:
                raw = response.read(3*2**20+1)
            with lock:
                if len(raw) > 3*2**20 or len(raw)+transferred > BUDGET:
                    raise ValueError("Image acquisition exceeded the frozen download limit")
                transferred += len(raw)
            with path.open("xb") as output:
                output.write(raw)
        return path

    with ThreadPoolExecutor(max_workers=10) as executor:
        list(executor.map(obtain, [row for kind in STRATA for row in pools[kind][:24]]))
    for kind in STRATA:
        count = 0
        for row in pools[kind]:
            if count == 24:
                break
            path = obtain(row)
            original = read_source(path)
            if original.shape[:2] != (row["height"], row["width"]):
                raise ValueError("Source geometry mismatch")
            candidate = {**row, "sha256": sha256(path.read_bytes()).hexdigest(), "phash": _perceptual_hash(original),
                         "split": "development" if count < 12 else "test"}
            try:
                check_disjoint([*prior, *accepted], [candidate])
            except ValueError:
                excluded.append(candidate["source"])
                continue
            accepted.append(candidate)
            count += 1
        if count != 24:
            raise ValueError(f"Only {count} eligible unique sources for {kind}")
        print(f"{kind}: {count} sources", flush=True)
    check_disjoint(prior, accepted)
    return {"annotation_sha256": sha256(payload).hexdigest(), "excluded_near_duplicates": excluded,
            "eligible_by_stratum": {k: len(p) for k, p in pools.items()},
            "received_bytes": transferred, "sources": accepted,
            "categories": [row for row in coco["categories"] if row["name"] in CLASSES]}


def make_detector(checkpoint):
    if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_HASH:
        raise ValueError("Incorrect NanoDet checkpoint")
    cv2.setNumThreads(1)
    return NanoDet(checkpoint, classes=CLASSES)


def acquire_candidates(detector, image):
    blob, mapping = detector.preprocess(Frame(0, 0., "still", image))
    outputs = detector.infer_heads(blob)
    boxes, full_scores = detector.decode_candidates(outputs, mapping, confidence=.05, full_scores=True)
    allowed = full_scores[:, detector.class_ids]
    winners = np.argmax(np.where(np.isfinite(full_scores), full_scores, -1.), axis=1)
    return boxes, allowed, winners


def read_image(root, row):
    path = root / "originals" / row["file_name"]
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Original content digest mismatch")
    return read_source(path)


def cache(root, manifest, checkpoint, split, frozen):
    detector = make_detector(checkpoint)
    selected = [r for r in manifest["sources"] if r["split"] == split]
    items = []
    for row in selected:
        image = read_image(root, row)
        boxes, allowed, winners = acquire_candidates(detector, image)
        native = detector.detect(detector.preprocess(Frame(0, 0., "still", image)))
        items.append({"source": row["source"], "boxes": boxes.tolist(), "allowed": allowed.tolist(),
                      "winners": winners.tolist(), "native": [
                          {"box": det.box, "score": det.score, "class": max(det.class_scores, key=lambda r:r[1])[0]}
                          for det in native]})
    save_json(root / f"{split}.json", {"labels": detector.labels, "rows": items,
              "manifest_sha256": sha256((root/"manifest.json").read_bytes()).hexdigest(),
              "frozen_sha256": sha256(frozen.read_bytes()).hexdigest() if frozen else None,
              "checkpoint_sha256": CHECKPOINT_HASH})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    prior = json.loads(args.previous.read_text(encoding="utf-8"))
    manifest_path = args.root / "manifest.json"
    if args.stage == "prepare":
        if manifest_path.exists() or args.archive is None:
            parser.error("Supply the local COCO archive and a fresh manifest destination")
        save_json(manifest_path, acquire(args.archive, prior, args.root))
    else:
        if args.checkpoint is None or (args.stage == "test" and args.frozen is None):
            parser.error("Supply the checkpoint and the frozen development selection for test")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        check_disjoint(prior["sources"], manifest["sources"])
        if args.stage == "test":
            frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
            if frozen["manifest_sha256"] != sha256(manifest_path.read_bytes()).hexdigest():
                parser.error("Frozen selection does not match the manifest")
        cache(args.root, manifest, args.checkpoint, args.stage, args.frozen)


if __name__ == "__main__":
    main()
