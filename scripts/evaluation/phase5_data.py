"""Prepare sources or cache NanoDet observations separated by experiment split."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import cv2

from video_tracking.neural import NanoDet
from video_tracking.video import Frame
from visual_quality.dataset import CLASSES, conditions, degrade, prepare, read_source, verify_isolation
from visual_quality.features import quality_features
from visual_quality.matching import match


CHECKPOINT_HASH = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"


def dump(file, data):
    file.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def cache(manifest, images, checkpoint, stream, heldout):
    verify_isolation(manifest["sources"])
    if any(a != b for _, _, _, a, b in manifest["near_neighbors"]):
        raise ValueError("Cross-split near-neighbor audit requires review")
    if sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_HASH:
        raise ValueError("Unexpected NanoDet checkpoint")
    cv2.setNumThreads(1)
    detector = NanoDet(checkpoint, classes=CLASSES)
    sources = [row for row in manifest["sources"] if (row["split"] == "test") == heldout]
    dump(stream, {"checkpoint": CHECKPOINT_HASH, "annotation": manifest["annotation_sha256"],
                  "versions": {name: version(name) for name in ("numpy", "opencv-contrib-python")},
                  "threads": cv2.getNumThreads(), "sources": [row["source"] for row in sources]})
    for n, source in enumerate(sources):
        path = images / source["file_name"]
        if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Source digest changed: {path}")
        image = read_source(path)
        if n == 0:
            detector.detect(detector.preprocess(Frame(0, 0., "still", image)))
            quality_features(image, [])
        for kind, level in conditions(source["split"]):
            raster, params = degrade(image, kind, level, source["source"])
            start = perf_counter()
            detections = detector.detect(detector.preprocess(Frame(0, 0., "still", raster)))
            detected = perf_counter()
            quality, features = quality_features(raster, detections)
            featured = perf_counter()
            outcomes, missed = match(detections, source["truth"])
            dump(stream, {
                "source": source["source"], "split": source["split"], "kind": kind, "level": level,
                "params": params, "raster_sha256": sha256(raster.tobytes()).hexdigest(),
                "detector_ms": (detected - start)*1000, "feature_ms": (featured - detected)*1000,
                "quality": quality, "truth": source["truth"], "missed": missed,
                "detections": [{**outcome, "features": row, "box": det.box}
                               for outcome, row, det in zip(outcomes, features, detections)],
            })
        if n % 10 == 0:
            print(f"Cached {n+1}/{len(sources)} sources", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "test"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--freeze", type=Path, help="Required frozen fitting artifact for test extraction")
    args = parser.parse_args()
    manifest = args.root / "manifest.json"
    images = args.root / "originals"
    if args.stage == "prepare":
        if manifest.exists():
            parser.error("Manifest already exists")
        data = prepare(args.root / "annotations.zip", images)
        with manifest.open("x", encoding="utf-8") as stream:
            dump(stream, data)
        print(f"Sources: {len(data['sources'])}. Near neighbors: {data['near_neighbors']}")
    else:
        if args.checkpoint is None:
            parser.error("Supply the local NanoDet checkpoint")
        if args.stage == "test":
            if args.freeze is None:
                parser.error("Freeze fitting and calibration before test extraction")
            frozen = json.loads(args.freeze.read_text(encoding="utf-8"))
            loaded = json.loads(manifest.read_text(encoding="utf-8"))
            if frozen["annotation"] != loaded["annotation_sha256"] or set(frozen["sources"]) & {
                row["source"] for row in loaded["sources"] if row["split"] == "test"
            }:
                parser.error("The freeze and test source manifests are incompatible")
        else:
            loaded = json.loads(manifest.read_text(encoding="utf-8"))
        destination = args.root / f"{args.stage}.jsonl"
        if destination.exists():
            parser.error("Observation cache already exists")
        draft = destination.with_suffix(".part")
        with draft.open("x", encoding="utf-8") as stream:
            cache(loaded, images, args.checkpoint, stream, args.stage == "test")
        draft.rename(destination)


if __name__ == "__main__":
    main()
