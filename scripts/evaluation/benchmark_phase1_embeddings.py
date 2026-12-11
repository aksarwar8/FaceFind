"""Measure AdaFace real-crop batch/runtime configurations in fresh processes."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from face_engine.research_models import ADAFACE_MODEL, AdaFaceEmbedder
from face_engine.timing import capture, span, summarize
from scripts.evaluation.phase1_cohorts import AlignedCohort
from scripts.evaluation.phase1_common import (
    assert_pins, describe_ms, elapsed_ms, peak_rss_bytes, read, sha256, write,
)


def graph_report():
    model = onnx.load(ADAFACE_MODEL, load_external_data=False)
    return {"model_sha256": sha256(ADAFACE_MODEL), "model_bytes": ADAFACE_MODEL.stat().st_size,
            "onnx_ir": model.ir_version, "opsets": {entry.domain: entry.version for entry in model.opset_import},
            "operators": dict(Counter(node.op_type for node in model.graph.node)),
            "opencv_cpu_features": cv2.getCPUFeaturesLine(), "runtime": ort.__version__,
            "available_providers": ort.get_available_providers(),
            "int8_model": None, "reason": "Separate permission to create an AdaFace-derived checkpoint was not established."}


def ort_profile(crops, work):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(work / "adaface")
    session = ort.InferenceSession(str(ADAFACE_MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    tensors = np.concatenate([AdaFaceEmbedder.preprocess_crop(crop) for crop in crops], axis=0)
    session.run(None, {session.get_inputs()[0].name: tensors})
    trace = Path(session.end_profiling())
    events = read(trace)
    operations = {}
    for row in events:
        if row.get("cat") == "Node":
            key = row.get("args", {}).get("op_name", "unknown")
            value = operations.setdefault(key, {"calls": 0, "total_us": 0})
            value["calls"] += 1
            value["total_us"] += row["dur"]
    return {"kernel_event_wall_us_by_operator": operations, "profiled_faces": len(crops)}


def measure(args, crops):
    started = perf_counter_ns()
    model = AdaFaceEmbedder()
    initialization = elapsed_ms(started, perf_counter_ns())
    selected = crops[:args.batch]
    if len(selected) != args.batch:
        raise ValueError("The frozen calibration cohort is insufficient")
    first_start = perf_counter_ns()
    first = model.get_embeddings(selected)
    first_ms = elapsed_ms(first_start, perf_counter_ns())
    for _ in range(args.warmups):
        model.get_embeddings(selected)
    measurements, model_ms, call_counts = [], [], []
    sequential_ms = []

    def time_singletons():
        began = perf_counter_ns()
        model.get_embeddings(selected, batch_size=1)
        sequential_ms.append(elapsed_ms(began, perf_counter_ns()))

    if args.paired:
        for _ in range(args.warmups):
            model.get_embeddings(selected, batch_size=1)
    for index in range(args.repetitions):
        if args.paired and index % 2 == 0:
            time_singletons()
        with capture() as trace, span("request"):
            started = perf_counter_ns()
            vectors = model.get_embeddings(selected)
            measurements.append(elapsed_ms(started, perf_counter_ns()))
        stage = summarize(trace)["embedding_inference"]
        model_ms.append(stage["inclusive_ms"])
        call_counts.append(stage["calls"])
        if args.paired and index % 2 != 0:
            time_singletons()
    sequential = model.get_embeddings(selected, batch_size=1)
    vectors, sequential = np.asarray(vectors), np.asarray(sequential)
    stats = model.session.get_session_options()
    # Use true cosine even when roundoff leaves the normalized norm a few ulps from one.
    v64, s64 = vectors.astype(np.float64), sequential.astype(np.float64)
    cosine = np.sum(v64 * s64, axis=1) / (np.linalg.norm(v64, axis=1) * np.linalg.norm(s64, axis=1))
    return {"requested_size": args.batch, "actual_embedding_calls": call_counts,
            "cold_initialization_ms": initialization, "first_encode_ms": first_ms,
            "encode": describe_ms(measurements), "inference": describe_ms(model_ms),
            "warmups": args.warmups, "throughput_faces_s": 1000 * args.batch * len(measurements) / sum(measurements),
            "inference_faces_s": 1000 * args.batch * len(model_ms) / sum(model_ms),
            "peak_process_working_set_bytes": peak_rss_bytes(), "output_shape": list(first.shape),
            "minimum_cosine": min(1.0, float(np.min(cosine))),
            "max_abs_difference": float(np.max(np.abs(vectors - sequential))),
            "max_unit_norm_error": float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1))),
            "matched_singleton_encode": describe_ms(sequential_ms),
            "matched_singleton_faces_s": (1000 * args.batch * len(sequential_ms) / sum(sequential_ms)
                                          if sequential_ms else None),
            "input_sha256": hashlib.sha256(b"".join(crop.tobytes() for crop in selected)).hexdigest(),
            "config": {"max_batch_size": model.max_batch_size, "intra": stats.intra_op_num_threads,
                       "inter": stats.inter_op_num_threads, "mode": str(stats.execution_mode),
                       "graph": str(stats.graph_optimization_level), "opencv_threads": cv2.getNumThreads()},
            "trace_profile": ort_profile(selected, args.ort_profile_dir) if args.ort_profile_dir else None}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32), default=1)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--ort-profile-dir", type=Path)
    parser.add_argument("--paired", action="store_true", help="Alternate batch-first and singleton-first timing")
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()
    assert_pins()
    if args.output.exists() or args.repetitions < 1 or args.warmups < 0:
        parser.error("Use a new output, positive repetitions and nonnegative warmups")
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    result = graph_report() if args.graph_only else measure(args, AlignedCohort().calibration())
    write(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("trace_profile",)}))


if __name__ == "__main__":
    main()
