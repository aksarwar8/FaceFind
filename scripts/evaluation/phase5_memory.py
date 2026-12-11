"""Measure a fresh NanoDet-only process and an optional metadata process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2

from scripts.evaluation.phase1_common import peak_rss_bytes
from video_tracking.neural import NanoDet
from video_tracking.video import Frame
from visual_quality.artifacts import load_frozen, save_json
from visual_quality.dataset import CLASSES, degrade, read_source
from visual_quality.inference import annotate


def worker(args):
    cv2.setNumThreads(1)
    data = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    model = calibration = None
    if args.mode == "metadata":
        frozen = load_frozen(args.frozen)
        model = frozen["models"]["mlp_combined"]
        calibration = frozen["calibration"]["mlp_combined"]["platt"]
    detector = NanoDet(args.checkpoint, classes=CLASSES)
    rows = [row for row in data["sources"] if row["split"] == "test"]
    for row in rows:
        image = read_source(args.root / "originals" / row["file_name"])
        for kind, level in (("original", 0), ("noise", 3)):
            raster, _ = degrade(image, kind, level, row["source"])
            detections = detector.detect(detector.preprocess(Frame(0, 0., "still", raster)))
            if model is not None:
                annotate(raster, detections, model, calibration)
    return {"peak_bytes": peak_rss_bytes(), "images": len(rows)*2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "frozen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("detector", "metadata"))
    args = parser.parse_args()
    if args.mode:
        print(json.dumps(worker(args)))
    elif args.output is None:
        parser.error("Provide an output path")
    else:
        command = [sys.executable, "-m", "scripts.evaluation.phase5_memory", "--root", str(args.root),
                   "--checkpoint", str(args.checkpoint), "--frozen", str(args.frozen)]
        runs = {mode: [] for mode in ("detector", "metadata")}
        for order in (("detector", "metadata"), ("metadata", "detector"), ("detector", "metadata")):
            for mode in order:
                runs[mode].append(json.loads(subprocess.check_output([*command, "--mode", mode], text=True)))
        peaks = {key: max(row["peak_bytes"] for row in rows) for key, rows in runs.items()}
        save_json(args.output, {"scope": "fresh process peak RSS, 36 originals and level-3 noise; exported MLP plus Platt",
                                "runs": runs, "max_bytes": peaks,
                                "additional_peak_bytes": peaks["metadata"]-peaks["detector"]})


if __name__ == "__main__":
    main()
