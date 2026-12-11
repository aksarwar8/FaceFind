"""Verify, render and publish numeric Phase 8 research artifacts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import shutil

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from generic_vision.data import digest
from scripts.evaluation.phase6_publish import regression
from visual_quality.artifacts import save_json


def curves(frozen, task, output):
    fig, (loss, score) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, row in frozen["runs"].items():
        if row["config"]["task"] != task:
            continue
        history = row["history"]
        epochs = [entry["epoch"] for entry in history]
        line, = loss.plot(epochs, [entry["validation"]["loss"] for entry in history], label=name)
        loss.plot(epochs, [entry["train"]["loss"] for entry in history], "--", alpha=.55, color=line.get_color())
        values = [entry["validation"]["macro_f1"] if task == "classification"
                  else entry["validation"]["iou"][1] for entry in history]
        score.plot(epochs, values, color=line.get_color(), label=name)
        chosen = row["selected_epoch"]
        score.scatter([chosen], [values[chosen-1]], color=line.get_color(), s=26, zorder=5)
    loss.set(xlabel="Epoch", ylabel="Objective value", title="Training (dashed) and validation (solid)")
    score.set(xlabel="Epoch", ylabel="Macro F1" if task == "classification" else "Foreground IoU",
              title="Validation score and selected checkpoint")
    score.legend(fontsize=8, loc="lower right")
    for axis in (loss, score):
        axis.grid(alpha=.22)
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)


def publish(root, dest):
    runs = root/"runs"
    frozen_path = runs/"frozen.json"
    frozen = json.loads(frozen_path.read_bytes())
    manifest_path = root/"manifest.json"
    heldout_path = root/"heldout.json"
    export_path = root/"exports/export.json"
    if (frozen["manifest_sha256"] != digest(manifest_path)
            or json.loads(heldout_path.read_bytes())["frozen_sha256"] != digest(frozen_path)):
        raise ValueError("Dataset, selection and scoring artifact bindings disagree")
    export = json.loads(export_path.read_bytes())
    for name, row in frozen["runs"].items():
        if digest(runs/name/"best.pt") != row["checkpoint_sha256"]:
            raise ValueError("Best-checkpoint digest mismatch")
    for task, entry in export["models"].items():
        if (digest(root/"exports"/f"{task}.onnx") != entry["onnx_sha256"]
                or entry["experiment"] != frozen["selected"][task]):
            raise ValueError("Export artifact differs from validation-selected model")
    tests = regression(root/"python.txt", root/"javascript.txt")
    manifest = json.loads(manifest_path.read_bytes())
    summary = Counter((row["split"],row["label"]) for row in manifest["rows"])
    stats = {"split_counts": {f"{split}/{name}": count for (split,name),count in sorted(summary.items())},
             "licenses": dict(Counter(str(row["license"]) for row in manifest["rows"])),
             "selected_original_bytes": sum((root/"images"/f"{row['id']:012d}.jpg").stat().st_size
                                            for row in manifest["rows"]),
             "selected_mask_bytes": sum((root/"masks"/f"{row['id']:012d}.png").stat().st_size
                                        for row in manifest["rows"])}
    dest.mkdir(parents=True, exist_ok=False)
    for path in (manifest_path, frozen_path, heldout_path, export_path):
        shutil.copyfile(path, dest/path.name)
    save_json(dest/"regression.json", tests)
    save_json(dest/"cohort-summary.json", stats)
    for task in frozen["selected"]:
        curves(frozen, task, dest/f"{task}-curves.svg")
    save_json(dest/"checksums.json", {"files": {p.name: digest(p) for p in sorted(dest.iterdir())}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.root, args.destination)
