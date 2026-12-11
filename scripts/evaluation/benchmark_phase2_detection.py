"""Fixed Phase 2 cohorts, matched metrics, and interleaved detector latency."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from pathlib import Path
import random
from time import perf_counter_ns

import cv2
import numpy as np

from face_engine.detection_strategy import DetectionSettings, tiles_for
from face_engine.research_models import StridePaddedSCRFD
from .benchmark_phase2_baseline import build_cpu_detector
from .compare_widerface_detectors import validate_image_path
from .phase1_common import EVAL, assert_pins, describe_ms, environment, peak_rss_bytes, write
from .phase2_metrics import BUCKETS, ap_at_floor, buckets, cohorts, failure_masks, paired_recall_delta, ranked_matches


def candidates(split):
    core = {
        "single": DetectionSettings(),
        "640": DetectionSettings(kind="multiscale", scales=(640,)),
        "640+1280": DetectionSettings(kind="multiscale", scales=(640, 1280)),
        "1600": DetectionSettings(kind="multiscale", scales=(1600,)),
        "1280+1600": DetectionSettings(kind="multiscale", scales=(1280, 1600)),
        "tile640-25": DetectionSettings(kind="tiled", include_full=False),
        "full+640-15": DetectionSettings(kind="tiled", overlap=.15),
        "full+640-25": DetectionSettings(kind="tiled"),
        "full+640-35": DetectionSettings(kind="tiled", overlap=.35),
        "full+1024-25": DetectionSettings(kind="tiled", tile_width=1024, tile_height=1024),
        "adaptive": DetectionSettings(kind="adaptive"),
    }
    if split == "development":
        core.update({
            "1280+1600-nms45": DetectionSettings(kind="multiscale", scales=(1280, 1600), merge_iou=.45),
        })
    return core


class ReuseInputs:
    """Deduplicate model work within an image in the quality pass only."""
    def __init__(self, adapter):
        self.adapter = adapter
        self.cache = {}

    def detect(self, raster):
        payload = np.ascontiguousarray(raster)
        key = (payload.shape, hashlib.sha256(memoryview(payload)).digest())
        if key not in self.cache:
            self.cache[key] = self.adapter.detect(raster)
        return self.cache[key]


def shapes(adapter, settings):
    session = adapter.model.session
    result = {}
    pending = {640, 1280, *(edge for v in settings.values() for edge in v.scales)}
    for edge in sorted(pending):
        # Verify the maximum square extent and one representative non-square tensor.
        for height in (edge, edge//64*32):
            tensor = np.zeros((1, 3, height, edge), dtype=np.float32)
            outputs = session.run(None, {session.get_inputs()[0].name: tensor})
            anchors = [(height//stride)*(edge//stride)*2 for stride in (8, 16, 32)]
            if [list(v.shape) for v in outputs] != [[count, width] for width in (1, 4, 10) for count in anchors]:
                raise RuntimeError("SCRFD output caps or order differ from the verified graph contract")
            result[f"{edge}x{height}"] = [list(v.shape) for v in outputs]
    return result


def diagnostic_image(root, name, image, labels, matched, predictions, missed):
    canvas = image.copy()
    for i, (x1, y1, x2, y2) in enumerate(labels):
        cv2.rectangle(canvas, (round(x1), round(y1)), (round(x2), round(y2)),
                      (20, 50, 235) if i in missed else (60, 205, 40), 2)
    for i, idx, _ in matched:
        if idx is None:
            x, y, w, h = predictions[i]["bbox"]
            cv2.rectangle(canvas, (round(x), round(y)), (round(x+w), round(y+h)), (245, 170, 0), 2)
    if not cv2.imwrite(str(root / (name + ".jpg")), canvas):
        raise OSError("Could not write local diagnostic example")


def score(aggregate, pred, labels, masks):
    matched, missed = ranked_matches(labels, pred, .50)
    high, _ = ranked_matches(labels, pred, .75)
    aggregate["events50"].extend((pred[i]["confidence"], idx is not None) for i, idx, _ in matched)
    aggregate["events75"].extend((pred[i]["confidence"], idx is not None) for i, idx, _ in high)
    numbers = Counter({"tp": len(labels)-len(missed), "fp": len(pred)-len(labels)+len(missed),
                       "fn": len(missed), "duplicates": sum(duplicate for _, _, duplicate in matched)})
    aggregate["counts"].update(numbers)
    gt_sizes = buckets(labels, range(len(labels)))
    miss_sizes = buckets(labels, missed)
    aggregate["small"].append((gt_sizes[0]-miss_sizes[0], gt_sizes[0]))
    aggregate["gt"] += gt_sizes
    aggregate["missed"] += miss_sizes
    for name, indices in masks.items():
        aggregate["strata"][name].update({"gt": len(indices), "missed": sum(i in missed for i in indices)})
    return matched, missed


def finish(data, latencies, calls, strata):
    v = data["counts"]
    gt_count = v["tp"]+v["fn"]
    predictions = v["tp"]+v["fp"]
    ap50, pr = ap_at_floor(data["events50"], gt_count)
    ap75, _ = ap_at_floor(data["events75"], gt_count)
    return {**v, "predictions": predictions, "precision": v["tp"]/predictions, "recall": v["tp"]/gt_count,
            "f1": 2*v["tp"]/(predictions+gt_count), "fp_per_image": v["fp"]/len(calls),
            "duplicate_fp_fraction": v["duplicates"]/predictions,
            "height_buckets": {key: {"gt": int(gt), "tp": int(gt-miss), "recall": float(1-miss/gt) if gt else None}
                               for key, gt, miss in zip(BUCKETS, data["gt"], data["missed"])},
            "ap50_retained_scores": ap50, "ap75_retained_scores": ap75, "pr50": pr,
            "quality_pass_calls_no_reuse": sum(calls), "mean_calls": sum(calls)/len(calls),
            "max_calls": max(calls), "latency": describe_ms(latencies), "geometry": strata,
            "failure_strata": dict(data["strata"])}


def run(args):
    assert_pins()
    names, available, manifest = cohorts()
    keys = names[args.split]
    settings = candidates(args.split)
    if args.only:
        settings = {key: settings[key] for key in args.only}
    info = environment()
    base = build_cpu_detector()
    graph_check = shapes(base, settings)
    detector = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    all_stats = {key: {"events50": [], "events75": [], "counts": Counter(), "small": [],
                       "gt": np.zeros(3, dtype=int), "missed": np.zeros(3, dtype=int),
                       "strata": defaultdict(Counter)} for key in settings}
    order_rng = random.Random(927)
    cases = []
    for key in keys:
        img = cv2.imread(str(validate_image_path(key)), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("Fixed cohort contains an unreadable input")
        cases.append((img, available[key]))
    peak_start = peak_rss_bytes()
    # Separate cache-free latency from the shared-input accuracy pass.
    detector.adapter = base
    durations, calls = defaultdict(list), defaultdict(list)
    for name, config in settings.items():
        detector.detect_profiled(cases[0][0], config)
    print(f"{args.split}: tensor checks and warm-up complete", flush=True)
    for case in (cases[:6] * 2):
        shuffled = list(settings.items())
        order_rng.shuffle(shuffled)
        for name, config in shuffled:
            start = perf_counter_ns()
            detector.detect_profiled(case[0], config)
            durations[name].append((perf_counter_ns()-start)/1e6)
    peak_timing = peak_rss_bytes()
    print(f"{args.split}: interleaved timing complete", flush=True)
    geometry, diag = defaultdict(Counter), set()
    private = EVAL / "phase2_development_failure_examples"
    if args.examples:
        private.mkdir(exist_ok=False)
    reused = 0
    for case_number, (img, boxed) in enumerate(cases, 1):
        h, w = img.shape[:2]
        masks = failure_masks(boxed, w, h, tiles_for(w, h, 640, 640, .25))
        boxes = [r[0] for r in boxed]
        detector.adapter = ReuseInputs(base)
        for name, config in settings.items():
            pred, trace = detector.detect_profiled(img, config)
            calls[name].append(trace["calls"])
            geom = geometry[name]
            geom["suppressed"] += trace["suppressed"]
            geom["padded_pixels_total"] += trace["pixels"]
            geom["budget_fallbacks"] += bool(trace["fallback"])
            geom["supplemented"] += trace["calls"] > 1
            matched, missed = score(all_stats[name], pred, boxes, masks)
            if args.examples and name == "single" and len(diag) < 5:
                for label, ids in masks.items():
                    if label not in diag and missed.intersection(ids):
                        diagnostic_image(private, label, img, boxes, matched, pred, missed)
                        diag.add(label)
                        break
        reused += len(detector.adapter.cache)
        if case_number % 12 == 0:
            print(f"{args.split}: {case_number}/{len(cases)}", flush=True)
    results = {name: finish(all_stats[name], durations[name], calls[name], dict(geometry[name])) for name in settings}
    if "single" in settings:
        for name in results:
            results[name]["small_recall_delta_bootstrap95"] = paired_recall_delta(all_stats["single"]["small"],
                                                                                 all_stats[name]["small"])
    return {"cohort": args.split, "cohort_size": len(cases), "cohort_sha256": hashlib.sha256(
            "\n".join(keys).encode()).hexdigest(), "manifest": manifest,
            "shape_check": graph_check, "settings": {k: asdict(v) for k,v in settings.items()},
            "memory": {"peak_before_timing_bytes": peak_start, "peak_after_timing_bytes": peak_timing,
                       "peak_end_process_bytes": peak_rss_bytes()},
            "timing": "fresh warm-ups + two interleaved passes over first six; no decode or cache",
            "quality_actual_unique_model_calls": reused, "diagnostics_saved": sorted(diag),
            "results": results, "environment": info}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--examples", action="store_true")
    options = parser.parse_args()
    if options.output.exists() or (options.examples and options.split != "development"):
        parser.error("Use a fresh output and keep diagnostics on development only")
    write(options.output, run(options))
