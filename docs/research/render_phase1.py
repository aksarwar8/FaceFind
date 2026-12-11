"""Render the six Phase 1 plots from frozen, sanitized benchmark summaries."""
from argparse import ArgumentParser
from pathlib import Path
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "phase1"
COLORS = ("#194f83", "#178974", "#d87329", "#7651a8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, destination, name):
    fig.tight_layout()
    fig.savefig(destination / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


def formatted(ax, title, x, y):
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)


def latency_breakdown(baseline, out):
    groups = {
        "Recognition inference": ("recognizer_session_run",),
        "Detection inference": ("detector_inference",),
        "JPEG and annotation": ("annotate", "jpeg_encoding", "jpeg_base64"),
        "Detector setup and postprocessing": ("detector_blob", "detector_resize", "detector_padding",
            "detector_nms", "detector_landmark_decode", "detector_box_decode",
            "landmark_and_box_mapping", "scrfd_adapter", "detection"),
        "Alignment and embedding overhead": ("face_alignment", "embedding_preprocessing",
            "embedding_inference", "embedding_normalization"),
        "Decode and color conversion": ("image_decode", "rgb_to_bgr"),
        "Gallery matching": ("matching", "similarity_calculation", "ranking_and_decision", "duplicate_resolution"),
        "Multipart and serialization": ("multipart", "response_schema_serialization", "json_render"),
        "Request root residual": ("request",),
    }
    rows = [row["timings"] for row in baseline["request_rows"] if row["phase"] == "warm" and row["timings"]]
    means = [statistics.mean(sum(trace.get(key, {}).get("exclusive_ms", 0) for key in keys)
                             for trace in rows) for keys in groups.values()]
    fig, ax = plt.subplots(figsize=(8.1, 4.4))
    ax.barh(list(groups), means, color=COLORS[0])
    ax.invert_yaxis()
    formatted(ax, f"Baseline request profiling ({len(rows)} complete warm traces)", "Mean exclusive wall time (ms)", "")
    save(fig, out, "phase1-latency-breakdown")


def batch_plots(batches, sequential, out):
    sizes = [row["requested_size"] for row in batches]
    for field, title, y, name in (
        ("p50", "Aligned crop encoding latency", "Warm p50 (ms per submitted group)", "phase1-batch-latency"),
        ("throughput", "Aligned crop encoding throughput", "Faces/s including preprocessing and normalization", "phase1-batch-throughput"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        def values(rows):
            return [row["encode"]["p50_ms"] if field == "p50" else row["throughput_faces_s"] for row in rows]
        ax.plot(sizes, values(batches), "o-", color=COLORS[0], label="One batched ORT call")
        if sequential:
            ax.plot(sizes, values(sequential), "s--", color=COLORS[1], label="One call per face")
            ax.legend(frameon=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, labels=sizes)
        formatted(ax, title, "Aligned faces per submitted group", y)
        save(fig, out, name)

    fig, ax = plt.subplots(figsize=(7, 4))
    for row in batches:
        x = row["throughput_faces_s"]
        y = row["peak_process_working_set_bytes"] / 2**20
        ax.scatter(x, y, color=COLORS[0])
        ax.annotate(f'N={row["requested_size"]}', (x, y), xytext=(6, 3), textcoords="offset points")
    ax.margins(x=.18)
    formatted(ax, "Aligned-crop encoding memory and throughput", "Faces/s", "Peak process working set (MiB)")
    save(fig, out, "phase1-memory-throughput")


def ablation_plots(api, recognition, out):
    names = list(api)
    labels = ["A  Frozen baseline", "B  Batch 2", "C  ORT intra 4", "D  Batch 2 + ORT intra 4"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = range(len(names))
    ax.bar([k - .16 for k in x], [api[k]["warm_client"]["p50_ms"] for k in names], .3,
           label="p50", color=COLORS[0])
    ax.bar([k + .16 for k in x], [api[k]["warm_client"]["p95_ms"] for k in names], .3,
           label="p95", color=COLORS[2])
    ax.set_xticks(list(x), labels, rotation=14, ha="right")
    ax.legend(frameon=False)
    formatted(ax, "End-to-end loopback API ablation", "Configuration", "Warm latency (ms)")
    save(fig, out, "phase1-ablation")

    fig, ax = plt.subplots(figsize=(7, 4))
    for index, key in enumerate(names):
        stats = recognition[key]["metrics"]
        x = api[key]["warm_client"]["p50_ms"]
        ax.scatter(x, 100 * stats["known_id_rate"], color=COLORS[index], marker="o", label=key)
        ax.scatter(x, 100 * stats["unknown_rejection"], color=COLORS[index], marker="s")
    ax.legend(frameon=False, ncol=4, loc="best")
    formatted(ax, "Held-out LFW accuracy and separate API latency",
              "Mixed-input API warm p50 (ms)", "Correct known (circle) / unknown (square), %")
    ax.set_ylim(0, 102)
    save(fig, out, "phase1-accuracy-latency")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    baseline = read(ROOT / "phase1-baseline.json")
    api = {"A": baseline, **{key: read(INPUT / f"api-{key}.json") for key in "BCD"}}
    recognition = read(INPUT / "recognition.json")["results"]
    sizes = (1, 2, 4, 8, 16, 32)
    batches = [read(INPUT / f"batch-{size}.json") for size in sizes]
    if (INPUT / "paired-32.json").exists():
        paired = [read(INPUT / f"paired-{size}.json") for size in sizes]
        sequential = [{**row, "encode": row["matched_singleton_encode"],
                       "throughput_faces_s": row["matched_singleton_faces_s"]} for row in paired]
    else:
        paired = batches
        sequential = None
    latency_breakdown(baseline, args.output_dir)
    batch_plots(paired, sequential, args.output_dir)
    ablation_plots(api, recognition, args.output_dir)


if __name__ == "__main__":
    main()
