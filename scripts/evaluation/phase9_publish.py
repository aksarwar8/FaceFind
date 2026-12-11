"""Publish verified local reliability results and operational checks."""
from argparse import ArgumentParser
from pathlib import Path
import json

from scripts.evaluation.phase6_publish import regression
from scripts.evaluation.verify_roadmap import digest, read, verify_entries
from visual_quality.artifacts import save_json


def publish(root, destination):
    before = read(Path("docs/research/phase8/regression.json"))
    after = regression(root/"python.txt", root/"javascript.txt")
    if after["python_passed"] <= before["python_passed"]:
        raise ValueError("Phase 9 regression output misses added cases")
    video = json.loads((root/"video.json").read_text(encoding="utf-8-sig"))
    classification = json.loads((root/"classifier-smoke.json").read_text(encoding="utf-8-sig"))
    segmentation = json.loads((root/"segmentation-smoke.json").read_text(encoding="utf-8-sig"))
    if video["frames"] != video["detector_calls"] or video["interval"] != 1 or video["frames"] != 7:
        raise ValueError("Video default-schedule smoke failed")
    audit = read(Path("docs/research/roadmap-baseline.json"))
    local_inventory = {"historical": verify_entries(Path("."), audit["historical_artifacts"]),
                       "checkpoints": verify_entries(Path("."), audit["model_hashes"])}
    source = read(Path("docs/research/phase8/export.json"))["models"]
    for task, row in source.items():
        if digest(Path("data/benchmarks/phase8/exports")/f"{task}.onnx") != row["onnx_sha256"]:
            raise ValueError("Phase 8 ONNX checkpoint changed")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("concurrency", "dependencies", "container"):
        save_json(destination/f"{name}.json", read(root/f"{name}.json"))
    save_json(destination/"regression.json", {"before": before, "after": after, "local_inventory": local_inventory,
                                              "video_smoke": video, "classification_smoke": classification,
                                              "segmentation_smoke": segmentation,
                                              "segmentation_mask_sha256": digest(root/"segmentation-smoke.png")})
    save_json(destination/"checksums.json", {"files": {path.name: digest(path) for path in destination.glob("*.json")}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.root, args.destination)
