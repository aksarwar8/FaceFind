"""Render the Phase 6 detector and geometry evidence as deterministic SVGs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"svg.hashsalt": "facefind-phase6", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .23,
                     "axes.prop_cycle": plt.cycler(color=["#1c5c85","#bd5625","#367c68","#804a8d","#876421"])})

LABELS = {"A":"Native .10", "B":"Native .40", "C":"Hard", "D":"Linear", "E":"Gaussian",
          "F":"DIoU", "H":"Platt", "I":"Combined"}
CORE = tuple("ABCDEFHI")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, directory, name):
    with (directory / f"{name}.svg").open("xb") as file:
        fig.savefig(file, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def thresholds(result, output):
    sweep = result["confidence_sweep"]
    x = sorted(map(float, sweep))
    for endpoint in ("precision", "recall"):
        fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
        ax.plot(x, [sweep[str(value)][endpoint] for value in x], marker="o")
        ax.axvline(.40, ls="--", color="#777777", label="Development choice")
        ax.set(title=f"Held-out {endpoint} by raw confidence floor", xlabel="Raw floor",
               ylabel=endpoint.title(), ylim=(0,1))
        ax.legend()
        save(fig, output, f"{endpoint}-threshold")


def compare(result, runtime, output):
    fig, ax = plt.subplots(figsize=(7,4.5), layout="constrained")
    for arm in ("A","B","C","D","E","F"):
        curve = result["arms"][arm]["pr_curve_micro"]
        ax.plot(curve["recall"], curve["precision"], label=LABELS[arm])
    ax.set(title="Held-out pooled precision–recall", xlabel="Recall", ylabel="Precision", xlim=(0,.66), ylim=(0,1))
    ax.legend(fontsize=8)
    save(fig, output, "precision-recall")

    names = ("A","C","D","E","F")
    for field, filename, ylabel in (("duplicate_fraction","duplicates","Duplicate fraction"),
                                    ("crowded","crowded","Recall among crowded objects")):
        fig, ax = plt.subplots(figsize=(8,4), layout="constrained")
        values = lambda row: row["groups"]["crowded"]["recall"] if field == "crowded" else row[field]
        common = [values(result["arms"]["A"])] + [values(result["equal_floor_suppression"][key]) for key in names[1:]]
        selected = [values(result["arms"][key]) for key in names]
        ax.bar([i-.17 for i in range(5)], common, width=.32, label="Common .10 floor")
        ax.bar([i+.17 for i in range(1,5)], selected[1:], width=.32, label="Frozen .40 floor")
        ax.set(title=ylabel + " by suppression method", ylabel=ylabel, xticks=range(5),
               xticklabels=[LABELS[key] for key in names])
        ax.legend()
        save(fig, output, filename)

    fig, ax = plt.subplots(figsize=(8,4.5), layout="constrained")
    positions = {"A":(5,5), "B":(-60,12), "C":(3,17), "D":(10,4), "E":(5,-11),
                 "F":(4,-24), "H":(-24,-17), "I":(8,27)}
    for name in CORE:
        ms = runtime["timings"][name]["postprocess_ms"]["p95_ms"]
        ap = result["arms"][name]["ap50"]
        ax.scatter(ms, ap, s=36)
        ax.annotate(f"{name} {LABELS[name]}", (ms, ap), xytext=positions[name],
                    textcoords="offset points", fontsize=8, arrowprops={"arrowstyle":"-", "alpha":.45})
    ax.set(title="Held-out subset AP50 versus postprocess latency",
           xlabel="Complete postprocess p95 (ms)", ylabel="COCOeval subset AP50")
    ax.margins(x=.24, y=.14)
    save(fig, output, "quality-latency")


def scale(geometry, output):
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    rows = geometry["complexity"]["rows"]
    counts = sorted(map(int,rows))
    for ax, names, title in zip(axes, (("native","hard","linear","gaussian","diou"),
                                      ("confidence","iou","hungarian","gated")), ("Suppression","Assignment")):
        for name in names:
            ax.plot(counts,[rows[str(n)][name]["p95_ms"] for n in counts],marker="o",label=name)
        ax.set(title=title,xlabel="Predictions (assignment targets = floor(¾ × predictions))",
               ylabel="p95 latency (ms)", xscale="log", yscale="log")
        ax.legend(fontsize=8)
    fig.suptitle("Synthetic algorithm timing by problem size")
    save(fig, output, "algorithm-scale")


def schematic(results, output):
    fig, axes = plt.subplots(2,2,figsize=(9,7),layout="constrained")
    for ax, label in zip(axes.flat,("duplicate","wrong_class","localization","missed")):
        case = results["examples"].get(label)
        if case is None:
            ax.set_axis_off()
            continue
        for kind, rows, color in (("truth", case["truth"], "#1c5c85"),
                                   ("emission", [case["predicted"]] if "predicted" in case else [], "#bd5625")):
            for entry in rows:
                x,y,x2,y2 = entry["box"]
                ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,color=color,lw=1.8,
                                       ls="--" if kind=="emission" else "-"))
                ax.text(x, y+max(6,case["height"]*.025),entry["class"],color=color,fontsize=8)
        ax.set(xlim=(0,case["width"]),ylim=(case["height"],0),aspect="equal",
               title=f"{label.replace('_',' ').title()} · COCO {case['source']}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Observed failure geometry · blue annotation, dashed orange emission")
    save(fig, output, "failure-cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    r, t, g = (read(args.source / f"{name}.json") for name in ("results", "runtime", "geometry"))
    thresholds(r, args.destination)
    compare(r, t, args.destination)
    scale(g, args.destination)
    schematic(r, args.destination)


if __name__ == "__main__":
    main()
