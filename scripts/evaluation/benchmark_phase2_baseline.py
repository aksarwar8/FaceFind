"""Reproduce the frozen Phase 0 SCRFD protocol using one dynamic CPU session."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort
from insightface.model_zoo.scrfd import SCRFD

from face_engine.research_models import SCRFD_MODEL
from .compare_widerface_detectors import (
    DEFAULT_MANIFEST, SCRFDKPSAdapter, load_annotations, load_fixed_manifest,
    match_image_predictions, resize_preserving_aspect, validate_annotation_matches,
    validate_image_path,
)
from .phase1_common import assert_pins, describe_ms, environment, peak_rss_bytes, sha256, write


def build_cpu_detector(*, dynamic=True):
    # Passing an existing session and disabling shape specialization prevents
    # InsightFace from allocating new ORT sessions when image dimensions vary.
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(SCRFD_MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    model = SCRFD(str(SCRFD_MODEL), session=session, static_shape_sessions=not dynamic)
    # ctx_id=-1 would reload the already CPU-only session in this library.
    model.prepare(ctx_id=0, det_thresh=.5, nms_thresh=.4, input_size=(1280, 1280))
    return SCRFDKPSAdapter(model)


def replay(adapter, image):
    raster, scale = resize_preserving_aspect(image)
    predictions = adapter.detect(raster)
    for row in predictions:
        row["bbox"] = [v / scale for v in row["bbox"]]
        row["landmarks"] = [v / scale for v in row["landmarks"]]
    return predictions


def totals(items):
    fields = ("true_positives", "false_positives", "false_negatives")
    result = {key: sum(row[key] for row in items) for key in fields}
    for field in ("matched_ground_truth_by_height", "ground_truth_by_height"):
        result[field] = {key: sum(row[field][key] for row in items) for key in items[0][field]}
    tp, fp, fn = (result[key] for key in fields)
    result.update(precision=tp / (tp + fp), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                  fp_per_image=fp / len(items), predictions=tp + fp, image_count=len(items))
    return result


def run(output):
    assert_pins()
    manifest, _, entries = load_fixed_manifest(DEFAULT_MANIFEST, limit=500)
    annotation_map = dict(load_annotations())
    validate_annotation_matches(entries, annotation_map)
    adapter = build_cpu_detector()
    fixed = build_cpu_detector(dynamic=False)
    comparable = []
    for key, _ in entries[:5]:
        image = cv2.imread(str(validate_image_path(key)), cv2.IMREAD_COLOR)
        dynamic, specialized = replay(adapter, image), replay(fixed, image)
        def rows(predictions):
            return np.asarray([r["bbox"] + r["landmarks"] + [r["confidence"]] for r in predictions])
        comparable.append({"dynamic_count": len(dynamic), "specialized_count": len(specialized),
                           "arrangement_allclose": bool(len(dynamic) == len(specialized)
                           and np.allclose(rows(dynamic), rows(specialized), atol=1e-3, rtol=1e-5))})
    del fixed
    items, latencies = [], []
    for index, (key, _) in enumerate(entries, 1):
        image = cv2.imread(str(validate_image_path(key)), cv2.IMREAD_COLOR)
        start = perf_counter_ns()
        rows = replay(adapter, image)
        latencies.append((perf_counter_ns() - start) / 1e6)
        items.append(match_image_predictions(annotation_map[key], rows))
        if index % 100 == 0:
            print(f"Frozen replay {index}/{len(entries)}", flush=True)
    value = {"protocol": "Phase 0 frozen 500, positive XYWH annotations -> XYXY, score-ordered one-to-one IoU >= .50",
             "scope": "timing includes resize, pad, inference, postprocess and geometry mapping; excludes decode and scoring",
             "manifest_sha256": sha256(manifest), "score_floor": .50, "model_nms_iou": .40,
             "providers": adapter.model.session.get_providers(),
             "summary": totals(items), "latency": describe_ms(latencies),
             "peak_process_working_set_bytes": peak_rss_bytes(), "inference_calls": len(entries),
             "inference_call_basis": "one InsightFace forward per exact padded input size",
             "engine": "single dynamic ORT session", "specialized_parity_probe": comparable,
             "ap": None, "environment": environment()}
    write(output, value)
    print(value["summary"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    run(args.output)
