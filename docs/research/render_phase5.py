"""Render Phase 5 figures from the saved research artifacts."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({"svg.hashsalt": "facefind-phase5", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .23,
                     "axes.prop_cycle": plt.cycler(color=["#1d4e89", "#b45c21", "#2c786c", "#814689"])})

NAMES = {"raw": "Raw confidence", "rule": "Quality rule", "logistic_confidence": "Confidence logistic",
         "logistic_quality": "Quality logistic", "logistic_combined": "Combined logistic",
         "mlp_combined": "Combined MLP", "raw+platt": "Raw + Platt",
         "logistic_combined+platt": "Logistic + Platt", "mlp_combined+platt": "MLP + Platt"}
PRIMARY = ("raw", "rule", "logistic_confidence", "logistic_quality", "logistic_combined", "mlp_combined")
SIGNALS = {"gaussian": "image_laplacian_var", "motion": "image_gradient_anisotropy",
           "resolution": "image_tenengrad", "underexposure": "image_dark_fraction",
           "overexposure": "image_bright_fraction", "contrast": "image_p90_p10",
           "noise": "image_noise_proxy", "jpeg": "image_blockiness", "occlusion": "image_local_contrast"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, dest, name):
    path = dest / (name + ".svg")
    with path.open("xb") as stream:
        fig.savefig(stream, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def severities(result, dest):
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), layout="constrained")
    features = result["quality_by_severity"]
    fig.suptitle("Held-out image-quality features by severity")
    for ax, (kind, key) in zip(axes.flat, SIGNALS.items()):
        rows = [features["original/0"][key]] + [features[f"{kind}/{k}"][key] for k in (1, 2, 3)]
        ax.plot(range(4), [row["p50"] for row in rows], marker="o")
        ax.set(title=kind.title(), ylabel=key.removeprefix("image_").replace("_", " "), xticks=range(4))
    fig.supxlabel("Severity (0 = original)")
    save(fig, dest, "quality-severity")

    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharey=True, layout="constrained")
    detector = result["detector_by_severity"]
    fig.suptitle("Held-out detector precision and recall by severity")
    for ax, kind in zip(axes.flat, SIGNALS):
        rows = [detector["original/0"]] + [detector[f"{kind}/{k}"] for k in (1, 2, 3)]
        for metric in ("precision", "recall"):
            ax.plot(range(4), [row[metric] for row in rows], marker="o", label=metric.title())
        ax.set(title=kind.title(), xticks=range(4), ylim=(0, 1))
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.supxlabel("Severity (0 = original)")
    save(fig, dest, "detector-severity")


def loss(fit, dest):
    model = fit["models"]["mlp_combined"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    trace = next(trial["history"] for trial in fit["trials"]["mlp_combined"] if trial["width"] == model["width"])
    for key, label in (("train_loss", "Train"), ("development_loss", "Development")):
        ax.plot([r["epoch"] for r in trace], [r[key] for r in trace], label=label)
    ax.axvline(model["epoch"], color="#777777", linestyle=":", label="Best development epoch")
    ax.set(title="Combined MLP training", xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.legend()
    save(fig, dest, "training-loss")


def discrimination(result, dest):
    for curve, x, y, title in (("roc", "fpr", "tpr", "ROC"), ("pr", "recall", "precision", "Precision–recall")):
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        for name in ("raw", "rule", "logistic_combined", "mlp_combined"):
            points = result["metrics"][name][curve]
            ax.plot(points[x], points[y], label=NAMES[name])
        if curve == "roc":
            ax.plot([0, 1], [0, 1], "--", color="#777777")
        else:
            metric = result["metrics"]["raw"]
            ax.axhline(metric["positives"]/metric["n"], linestyle="--", color="#777777", label="Prevalence")
        ax.set(title=f"Held-out {title}", xlabel=x.upper() if curve == "roc" else "Recall",
               ylabel=y.upper() if curve == "roc" else "Precision", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right", fontsize=8)
        save(fig, dest, curve)


def calibration(result, dest):
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    for model, row_axes in zip(("raw", "logistic_combined", "mlp_combined"), axes):
        for ax, mapping in zip(row_axes, ("", "platt", "temperature", "isotonic")):
            name = f"{model}+{mapping}" if mapping else model
            if name not in result["metrics"]:
                ax.set_axis_off()
                continue
            rows = [r for r in result["metrics"][name]["bins"] if r["count"]]
            x, y, n = ([row[k] for row in rows] for k in ("mean_probability", "correct_fraction", "count"))
            ax.plot([0, 1], [0, 1], "--", color="#777777")
            ax.plot(x, y, alpha=.6)
            ax.scatter(x, y, s=10 + 100*np.asarray(n)/max(n), alpha=.8)
            title = NAMES[model] + (f" · {mapping.title()}" if mapping else "")
            ax.set(title=title, xlim=(0, 1), ylim=(0, 1))
    fig.suptitle("Held-out reliability · area increases with bin count")
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Empirical correct fraction")
    save(fig, dest, "reliability")


def selection(result, dest):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name in ("raw", "rule", "logistic_combined", "mlp_combined"):
        points = result["risk_coverage"][name]
        ax.plot(points["coverage"], points["risk"], label=NAMES[name])
    ax.set(title="Held-out risk versus retained detections", xlabel="Coverage",
           ylabel="Incorrect among accepted", xlim=(.05, 1), ylim=(0, None))
    ax.legend()
    save(fig, dest, "risk-coverage")


def ablations(result, dest):
    metrics = result["metrics"]
    groups = ("confidence", "blur", "exposure_contrast", "resolution", "quality", "combined")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    x = np.arange(len(groups))
    for ax, metric, ylabel in zip(axes, ("roc_auc", "brier"), ("ROC-AUC", "Brier score")):
        for shift, method in ((-.18, "logistic"), (.18, "mlp")):
            ax.bar(x+shift, [metrics[f"{method}_{group}"][metric] for group in groups],
                   width=.36, label="Logistic" if method == "logistic" else "MLP")
        ax.axhline(metrics["raw"][metric], color="#777777", linestyle="--", label="Raw confidence")
        ax.set(ylabel=ylabel, xticks=x, xticklabels=[g.replace("_", " / ") for g in groups])
        ax.tick_params(axis="x", labelrotation=25)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Held-out feature ablations")
    save(fig, dest, "feature-ablation")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    feature = result["feature_ms"]["p50"]
    ms = []
    for name in PRIMARY:
        cost = result["prediction_ms"][name]["p50"]
        if name not in ("raw", "logistic_confidence"):
            cost += feature
        ms.append(cost)
    ax.bar(np.arange(len(PRIMARY)), [metrics[name]["accuracy_at_half"] for name in PRIMARY], color="#438682")
    ax.set(title="Emitted correctness accuracy versus incremental computation", ylabel="Accuracy at p ≥ .5",
           xticks=np.arange(len(PRIMARY)),
           xticklabels=[f"{NAMES[name]}\n{cost:.3f} ms" for name, cost in zip(PRIMARY, ms)],
           ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=20)
    ax.set_xlabel("One prediction plus one image feature pass where needed (median components)")
    save(fig, dest, "accuracy-computation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    compressed = args.source / "results.json.gz"
    if compressed.exists():
        with gzip.open(compressed, "rt", encoding="utf-8") as archive:
            result = json.load(archive)
    else:
        result = read(args.source / "results.json")
    fit = read(args.source / "frozen.json")
    severities(result, args.destination)
    loss(fit, args.destination)
    discrimination(result, args.destination)
    calibration(result, args.destination)
    selection(result, args.destination)
    ablations(result, args.destination)


if __name__ == "__main__":
    main()
