"""Render aggregate-only Phase 2 figures."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def labels(ax, heading, x, y):
    ax.set(title=heading, xlabel=x, ylabel=y)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)


def save(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


def scatter(rows, axes, out):
    figures = [
        ("small-recall-latency", "Small-face recall versus detector latency",
         lambda r: r["latency"]["p50_ms"], lambda r: 100*r["height_buckets"]["le_20_px"]["recall"],
         "Interleaved p50 detector time (ms)", "Recall for ≤20 px faces (%)"),
        ("fp-recall", "Precision cost across detector strategies",
         lambda r: r["fp_per_image"], lambda r: 100*r["recall"], "False positives per image", "Recall (%)"),
        ("calls-latency", "Detector inference count versus latency",
         lambda r: r["mean_calls"], lambda r: r["latency"]["p50_ms"], "Calls per image (holdout)", "Interleaved p50 detector time (ms)"),
    ]
    for name, title, x, y, xl, yl in figures:
        fig, ax = plt.subplots(figsize=(8.3, 4.4))
        for idx, key in enumerate(axes):
            row = rows[key]
            ax.scatter(x(row), y(row), label=key, marker=["o", "s", "D", "^", "P", "x"][idx % 6])
        labels(ax, title, xl, yl)
        ax.legend(frameon=False, fontsize=8, ncols=2)
        save(fig, out, name)


def run(source, out):
    held = load(source/"holdout.json")["results"]
    axes = [k for k in ("single", "640+1280", "1600", "1280+1600", "tile640-25",
                        "full+640-25", "full+1024-25", "adaptive") if k in held]
    fig, ax = plt.subplots(figsize=(8.3, 4.5))
    x = np.arange(3, dtype=float)
    step = .80/len(axes)
    for i, key in enumerate(axes):
        bars = [100*v["recall"] for v in held[key]["height_buckets"].values()]
        ax.bar(x + (i-(len(axes)-1)/2)*step, bars, step*.93, label=key)
    ax.set_xticks(x, ["≤20", ">20–40", ">40"])
    labels(ax, "WIDER FACE holdout recall by face height", "Original annotation height (px)", "Recall (%)")
    ax.legend(frameon=False, fontsize=8, ncols=3, loc="best")
    save(fig, out, "height-recall")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key in axes:
        values = np.asarray(held[key]["pr50"])
        ax.plot(values[:, 0], values[:, 1], label=key)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    labels(ax, "Custom IoU .50 precision–recall, score floor .50", "Recall", "Precision")
    ax.legend(frameon=False, fontsize=8, ncols=2)
    save(fig, out, "pr-retained-scores")

    scatter(held, axes, out)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    overlap = (15, 25, 35)
    ax.plot(overlap, [100*held[f"full+640-{p}"]["recall"] for p in overlap], "o-", label="All boxes")
    ax.plot(overlap, [100*held[f"full+640-{p}"]["height_buckets"]["le_20_px"]["recall"] for p in overlap],
            "s--", label="≤20 px")
    ax.set_xticks(overlap)
    labels(ax, "Nominal tile overlap ablation · full + 640px tiles", "Nominal overlap (%)", "Recall (%)")
    ax.legend(frameon=False)
    save(fig, out, "tile-overlap")

    fig, (first, second) = plt.subplots(1, 2, figsize=(11, 5.4))
    first.barh(axes, [100*held[k]["recall"] for k in axes], color="#23518a")
    second.barh(axes, [held[k]["latency"]["p95_ms"] for k in axes], color="#c96738")
    first.invert_yaxis()
    second.invert_yaxis()
    labels(first, "Detection coverage", "Recall (%)", "")
    labels(second, "Detector latency", "p95 (ms)", "")
    save(fig, out, "strategy-ablation")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent / "phase2")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(args.source_dir, args.output_dir)
