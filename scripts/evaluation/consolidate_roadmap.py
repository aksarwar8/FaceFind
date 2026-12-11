"""Build the final evidence registry and compact overview figure from saved results."""
from argparse import ArgumentParser
from pathlib import Path

from scripts.evaluation.verify_roadmap import digest, read
from visual_quality.artifacts import save_json


def evidence(root):
    research = root/"docs/research"

    def row(identifier, name, category, cohort, count, metric, config, artifact, reproduction, limitation, values,
            hardware="Intel Core i5-1155G7, Windows CPU for runtime measurements"):
        return {"id": identifier, "experiment": name, "evidence": category, "cohort": cohort,
                "independent_sources": count, "metric": metric, "configuration": config, "artifact": artifact,
                "reproduction": reproduction, "limitations": limitation, "values": values, "hardware": hardware,
                "artifact_sha256": digest(research/artifact)}

    baseline = read(research/"benchmark-aggregates.json")
    detection = baseline["widerface_retinaface_full500_seed42"]
    recognition = baseline["recognition_only_lfw"]
    cpu = read(research/"phase1/ablation.json")["results"]
    detection2 = read(research/"phase2/holdout.json")
    tracking3 = read(research/"phase3/holdout.json")["strategy"]
    calibration5 = read(research/"phase5/promotion.json")
    suppression = read(research/"phase6/results.json")["arms"]
    external = read(research/"phase7/quality.json")
    timing7 = read(research/"phase7/runtime.json")
    trained = read(research/"phase8/heldout.json")
    runtime = read(research/"phase9/concurrency.json")
    return [
        row("A", "Historical detection", "genuine-image subset evidence", "Seeded WIDER FACE validation subset",
            detection["images"], "Confidence-ordered detection F1 with one-to-one IoU ≥ .50",
            "YuNet and SCRFD-10G-KPS FP32", "benchmark-aggregates.json",
            "python -m scripts.evaluation.verify_roadmap --local", "Archive verification uses the saved aggregate. Selected subset and custom matching, distinct from official AP.",
            {key: {**detection["detectors"][key]["custom_metrics"],
                   "mean_ms": detection["detectors"][key]["latency_ms"]["mean_ms"]}
             for key in ("yunet", "scrfd_10g_kps")}),
        row("B", "Historical recognition", "genuine-image subset evidence", "LFW recognition-only gallery and probes",
            {"attempted_probes": 1313, "eligible_probes": 1020, "known_gallery": 200},
            "Correctly accepted known probes and false acceptances on eligible unknown probes",
            "Shared YuNet eligibility and per-model frozen calibration", "benchmark-aggregates.json",
            "python -m scripts.evaluation.verify_roadmap --local", "Archived aggregate uses eligible probes. Probe photos can share identity.",
            recognition["models"]),
        row("C", "AdaFace CPU ablation", "experimentally verified", "Phase 1 API timing and separate LFW parity",
            {"timing_images": 4, "timed_warm_requests_per_arm": 24, "parity_probes": 1313},
            "Client warm p95 and exact acceptance changes", "FP32 singleton and batch cap 2",
            "phase1/ablation.json", "python docs/research/render_phase1.py --output-dir data/benchmarks/portfolio-phase1",
            "Repeated requests share four inputs. Phase 1 report gives authorized input paths and full replay instructions.",
            {arm["configuration"]: {"p95_ms": arm["warm_client"]["p95_ms"],
                                    "acceptance_changes": arm["recognition"]["parity_vs_a"]["acceptance_changes"]}
             for arm in cpu[:2]}),
        row("D", "Advanced face detection", "genuine-image subset evidence", "Screened WIDER FACE holdout",
            detection2["cohort_size"], "IoU-.50 recall for annotation height ≤20 pixels",
            "Single SCRFD vs 1280+1600", "phase2/holdout.json",
            "python docs/research/render_phase2.py --output-dir data/benchmarks/portfolio-phase2", "Selected genuine subset. Resource and FP gates failed.",
            {name: detection2["results"][name]["height_buckets"]["le_20_px"] for name in ("single","1280+1600")}),
        row("E", "Procedural tracking", "verified only in controlled fixtures", "Encoded procedural clips",
            24, "Internal IDF1 and MOTA", "Greedy IoU and SORT-style association, interval 1",
            "phase3/holdout.json", "New-Item -ItemType Directory -Force data/benchmarks/portfolio-phase3; Copy-Item -LiteralPath docs/research/phase3/selection.json -Destination data/benchmarks/portfolio-phase3/selection.json; python -m scripts.evaluation.benchmark_phase3 --stage holdout --clips data/private/evaluation/phase3_objects_01 --destination data/benchmarks/portfolio-phase3",
            "Generated scene families and color detections. Internal metrics precede TrackEval integration.",
            {name: {key: tracking3[name]["video"]["all"][key] for key in ("idf1","mota")}
             for name in ("greedy","sort")}),
        row("F", "KITTI tracking", "externally evaluated", "Centered KITTI labeled training windows",
            {"recordings": 21, "frames": 1260}, "TrackEval IDF1 and HOTA, direct CPU frame p95",
            "Frozen NanoDet car detections, greedy or SORT/1 at .35/.10", "phase7/quality.json",
            "python -m scripts.evaluation.phase7_study score data/benchmarks/phase7 data/benchmarks/phase7/cache-a data/private/evaluation/phase4_assets/TrackEval data/benchmarks/phase7/new-score.json",
            "Short external windows and one road domain. Timing uses 12-frame prefixes and separate JSON.",
            {name: {"idf1": external["tracking"][name]["IDF1"], "hota": external["tracking"][name]["HOTA"],
                    "frame_p95_ms": timing7["arms"][name]["p95_ms"],
                    "simultaneous_vs_greedy": external["tracking"][name].get("IDF1_simultaneous")}
             for name in ("greedy","sort")}),
        row("G", "Probability calibration", "externally evaluated", "KITTI clean native A emissions",
            {"recordings": 21, "emissions": external["calibration"]["clean"]["support"]},
            "Brier mean squared probability error and ROC-AUC",
            "Frozen Phase 5 Platt and logistic maps versus raw car scores", "phase7/quality.json",
            "python -m scripts.evaluation.phase7_study score data/benchmarks/phase7 data/benchmarks/phase7/cache-a data/private/evaluation/phase4_assets/TrackEval data/benchmarks/phase7/new-calibration.json",
            "Conditional on retained predictions. Historical Phase 5 combined model uses COCO originals and variants.",
            {**{name: {k: m[k] for k in ("brier","roc_auc")} for name,m in
                external["calibration"]["clean"]["arms"].items()}, "historical_phase5_brier_gain":
                calibration5["brier_gain"]}),
        row("H", "Detection postprocessing", "genuine-image subset evidence", "Phase 6 COCO holdout",
            suppression["A"]["images"], "Operating precision and recall at exact class and IoU ≥ .50",
            "Native NMS floor .10 and .40", "phase6/results.json",
            "python docs/research/render_phase6.py --source docs/research/phase6 --destination data/benchmarks/portfolio-phase6",
            "Category-screened, source-disjoint subset. Higher floor lost recall and was rejected. The command renders archived results; full replay requires the Phase 6 preparation and candidate caches.",
            {name: {key: suppression[name][key] for key in ("precision","recall","fp_per_image")} for name in ("A","B")}),
        row("I", "PyTorch classification", "genuine-image subset evidence", "Phase 8 custom COCO split",
            {"train": 384, "validation": 80, "test": 96}, "Four-class test accuracy and macro F1",
            "Scratch vs validation-selected fine-tuned 18,812-parameter CNN", "phase8/heldout.json",
            "python -m generic_vision.evaluate data/benchmarks/phase8 data/benchmarks/phase8/runs data/benchmarks/phase8/new-heldout.json",
            "Balanced closed-set cohort. Locally pretrained on the same train sources via pixel supervision.",
            {name: {key: trained["heldout"][name][key] for key in ("accuracy","macro_f1")}
             for name in ("cnn_scratch","cnn_finetune")}),
        row("J", "PyTorch segmentation", "genuine-image subset evidence", "Phase 8 custom COCO split",
            {"train": 384, "validation": 80, "test": 96}, "Pooled foreground IoU and Dice",
            "Compact U-Net with BCE+Dice, 29,921 parameters", "phase8/heldout.json",
            "python -m generic_vision.evaluate data/benchmarks/phase8 data/benchmarks/phase8/runs data/benchmarks/phase8/new-heldout.json",
            "Target-present images evaluated at 64-pixel raster for these arms.",
            {name: {"foreground_iou": trained["heldout"][name]["iou"][1],
                    "foreground_dice": trained["heldout"][name]["f1"][1]}
             for name in ("unet_bce","unet_dice","unet_noaug")}),
        row("K", "API scheduling", "experimentally verified", "Phase 9 generic ASGI fixture",
            {"source_images": 6, "analysis_requests_per_arm": 18, "health_requests_per_arm": 18},
            "Scheduled arrival to response p95 and analysis completions per second",
            "Serialized inline or one guarded offloaded worker with same lock", "phase9/concurrency.json",
            "python -m scripts.evaluation.phase9_bench data/benchmarks/phase7 data/private/evaluation/phase4_assets/nanodet.onnx data/benchmarks/phase9/new-concurrency.json",
            "Normal ASGI transport with stand-in generic detector; host-only and no biometric service capacity claim.",
            runtime["summary"]),
        row("L", "Release controlled Studio", "verified only in controlled fixtures", "Synthetic group composites",
            {"composites": 5, "faces": 57}, "Correct known and correct unknown decisions",
            "Archived release and preferred CPU bundle", "benchmark-aggregates.json",
            "python -m scripts.evaluation.verify_roadmap --local", "Archive verification uses the saved aggregate. Approximate truth and overlapping calibration identities.",
            baseline["evaluation_studio_demo"]["counts"]),
    ]


def figures(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values = {row["id"]: row["values"] for row in rows}
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9), layout="constrained")
    panels = (
        ("KITTI tracking", ("Greedy/1", "SORT/1"), [values["F"][arm]["idf1"] for arm in ("greedy","sort")], "IDF1", 1),
        ("COCO training holdout", ("BCE", "BCE + Dice"), [values["J"][arm]["foreground_iou"]
                                                        for arm in ("unet_bce","unet_dice")], "Foreground IoU", 1),
        ("ASGI health probes", ("Inline","Worker"), [values["K"][arm]["health_latency"]["p95_ms"]
                                                    for arm in ("inline","worker")], "p95 latency (ms)", 180),
    )
    for ax, (title, labels, heights, unit, limit) in zip(axes, panels, strict=True):
        bars = ax.bar(labels, heights, color=("#336078", "#658456"), width=.55)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, ylabel=unit, ylim=(0,limit))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(destination, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    rows = evidence(Path.cwd())
    save_json(args.destination/"evidence.json", {"schema": 1, "experiments": rows,
              "additional_status": {"official_widerface_ap": "not evaluated", "biometric_checkpoint_int8": "blocked",
                                    "public_deployment": "not evaluated", "hosted_ci": "unverified",
                                    "long_horizon_multidomain_tracking": "unverified"}})
    figures(rows, args.destination/"benchmark-overview.svg")
    save_json(args.destination/"checksums.json",
              {"files": {p.name: digest(p) for p in sorted(args.destination.iterdir())}})
