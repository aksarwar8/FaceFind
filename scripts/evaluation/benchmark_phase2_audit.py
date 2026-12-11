"""Targeted failure diagnostics and an isolated working-set check."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import cv2

from face_engine.research_models import StridePaddedSCRFD
from .benchmark_phase2_baseline import build_cpu_detector, replay
from .benchmark_phase2_detection import candidates
from .compare_widerface_detectors import match_image_predictions, validate_image_path
from .phase1_common import assert_pins, peak_rss_bytes, write
from .phase2_metrics import cohorts


def run_memory(key):
    entries, _, _ = cohorts()
    setting = candidates("holdout")[key]
    detector = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    detector.adapter = build_cpu_detector()
    start = peak_rss_bytes()
    total = 0
    for name in entries["holdout"][:6]:
        image = cv2.imread(str(validate_image_path(name)), cv2.IMREAD_COLOR)
        _, trace = detector.detect_profiled(image, setting)
        total += trace["calls"]
    model = detector.adapter.model
    return {"strategy": key, "images": 6, "calls": total, "startup_peak_bytes": start,
            "isolated_process_peak_bytes": peak_rss_bytes(),
            "resolved_shapes": len(model.resolution_sessions),
            "distinct_resolved_sessions": len({id(v) for v in model.resolution_sessions.values()}),
            "scope": "six holdout timing fixtures; no AdaFace or cross-strategy ORT arena"}


def run_audit():
    entries, labels, _ = cohorts()
    adapter = build_cpu_detector()
    parts = {}
    for confidence in (.5, .35):
        tallies = Counter()
        adapter.score_threshold = confidence
        adapter.model.det_thresh = confidence
        for key in entries["development"][:8]:
            image = cv2.imread(str(validate_image_path(key)), cv2.IMREAD_COLOR)
            scores = match_image_predictions([r[0] for r in labels[key]], replay(adapter, image))
            tallies.update({k: scores[k] for k in ("true_positives", "false_positives", "false_negatives")})
            tallies["small_tp"] += scores["matched_ground_truth_by_height"]["le_20_px"]
            tallies["small_gt"] += scores["ground_truth_by_height"]["le_20_px"]
        parts[str(confidence)] = dict(tallies)
    adapter.score_threshold = adapter.model.det_thresh = .5
    detector = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    detector.adapter = adapter
    closeup = Counter()
    for key in entries["development"]:
        if closeup["cases"] >= 6:
            break
        x1, y1, x2, y2 = max((v[0] for v in labels[key]), key=lambda v: (v[2]-v[0])*(v[3]-v[1]))
        if y2-y1 < 80:
            continue
        image = cv2.imread(str(validate_image_path(key)), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        margin = .20*max(y2-y1, x2-x1)
        bounds = (max(0, int(x1-margin)), max(0, int(y1-margin)),
                  min(w, int(x2+margin)), min(h, int(y2+margin)))
        l, t, r, b = bounds
        view = image[t:b, l:r]
        zoom = 1280/max(view.shape[:2])
        size = (max(1,int((r-l)*zoom)), max(1,int((b-t)*zoom)))
        view = cv2.resize(view, size)
        truth = [[(x1-l)*size[0]/(r-l), (y1-t)*size[1]/(b-t),
                  (x2-l)*size[0]/(r-l), (y2-t)*size[1]/(b-t)]]
        closeup["cases"] += 1
        for edge in (1280, 640):
            pred = detector._detect_at_scale(view, edge)
            xyxy = [{"bbox": [x,y,x+w,y+h], "confidence": p["confidence"]}
                    for p in pred for x,y,w,h in [p["bbox"]]]
            closeup[f"matched_{edge}"] += match_image_predictions(truth, xyxy)["true_positives"]
            closeup[f"empty_{edge}"] += not pred
    return {"low_confidence_prefix_images": 8, "threshold_sensitivity": parts,
            "closeup": dict(closeup),
            "closeup_scope": "First six eligible development annotations >=80 pixels, largest face crop with a 20% margin, resampled to 1280. This does not replay the private historical closeups."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory", choices=tuple(candidates("holdout")))
    options = parser.parse_args()
    assert_pins()
    if options.output.exists():
        parser.error("Use a fresh output")
    write(options.output, run_memory(options.memory) if options.memory else run_audit())
