"""Compare all selected Phase 2 detector strategies on the frozen ten composites."""
from argparse import ArgumentParser
import base64
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from time import perf_counter_ns
from types import SimpleNamespace

import cv2
import numpy as np

from api.annotations import annotate_faces
from api.images import decode_image
from api.routes import add_embedding
from face_engine.cpu_settings import AdaFaceCPUSettings
from face_engine.pipeline import recognize_image
from face_engine.research_models import AdaFaceEmbedder, AdaFaceGalleryMatcher, StridePaddedSCRFD
from .benchmark_phase2_baseline import build_cpu_detector
from .benchmark_phase2_detection import candidates
from .phase1_common import SOURCE, assert_pins, describe_ms, lfw_path, read, environment, peak_rss_bytes, write
from .phase2_metrics import ranked_matches


def decode(payload):
    upload = SimpleNamespace(size=len(payload), file=BytesIO(payload))
    return cv2.cvtColor(decode_image(upload), cv2.COLOR_RGB2BGR)


def build_gallery(detector, embedder, source):
    gallery = {"names": [], "embeddings": np.empty((0, 512), dtype=np.float32)}
    aliases = {}
    for row in source["donor_manifest"]:
        if not row["gallery_image"]:
            continue
        image = decode(lfw_path(row["gallery_image"]).read_bytes())
        faces, _ = detector.detect_reference(image)
        if not faces:
            raise RuntimeError("Frozen reference could not be enrolled")
        face = max(faces, key=lambda item: item["bbox"][2]*item["bbox"][3])
        alias = f"reference-{len(aliases):02d}"
        aliases[row["identity"]] = alias
        add_embedding(gallery, alias, embedder.get_embedding(image, face))
    if len(gallery["names"]) != 50:
        raise RuntimeError("Unexpected gallery membership")
    return gallery, aliases


def outcomes(actual, predictions, aliases):
    paired, missed = ranked_matches([row["bbox"] for row in actual], predictions, .50)
    result = Counter({name: 0 for name in ("tp", "fp", "fn", "duplicate_fp", "known",
        "unknown", "known_correct", "unknown_correct", "unknown_false_accept",
        "known_wrong_identity", "known_unassigned", "accepted_extra", "alignment_errors",
        "embedding_errors", "known_missed", "unknown_missed")})
    result["known"] = sum(bool(r["known"]) for r in actual)
    result["unknown"] = len(actual)-result["known"]
    result["known_missed"] = sum(bool(actual[i]["known"]) for i in missed)
    result["unknown_missed"] = len(missed)-result["known_missed"]
    result["fn"] = len(missed)
    for index, truth, duplicate in paired:
        pred = predictions[index]
        recognized = pred["status"] == "recognised"
        if pred["status"] == "error":
            key = "alignment_errors" if pred["error"].startswith("alignment:") else "embedding_errors"
            result[key] += 1
        if truth is None:
            result["fp"] += 1
            result["accepted_extra"] += recognized
            result["duplicate_fp"] += duplicate
        else:
            result["tp"] += 1
            if pred["status"] == "error":
                continue
            actual_face = actual[truth]
            if actual_face["known"]:
                if not recognized:
                    result["known_unassigned"] += 1
                elif pred["identity"] == aliases[actual_face["identity"]]:
                    result["known_correct"] += 1
                else:
                    result["known_wrong_identity"] += 1
            elif recognized:
                result["unknown_false_accept"] += 1
            else:
                result["unknown_correct"] += 1
    return result


def run(output, names):
    assert_pins()
    models = StridePaddedSCRFD.__new__(StridePaddedSCRFD)
    models.adapter = build_cpu_detector()
    embedder = AdaFaceEmbedder(AdaFaceCPUSettings())
    matcher = AdaFaceGalleryMatcher()
    gallery, aliases = build_gallery(models, embedder, read(SOURCE / "group_source_manifest.json"))
    align = embedder.align_face

    def alignment_scope(image, row):
        try:
            return align(image, row)
        except Exception as error:
            raise ValueError("alignment: five-point crop failed") from error

    embedder.align_face = alignment_scope
    variants = {key: candidates("holdout")[key] for key in names}
    records = read(SOURCE / "group_annotations.json")
    payloads = [(SOURCE / "group_photos" / Path(scene["image"]).name).read_bytes() for scene in records]
    elapsed = defaultdict(list)
    calls = Counter()
    count = defaultdict(Counter)
    gallery_hash = hashlib.sha256(gallery["embeddings"].tobytes()).hexdigest()
    initial_state = models.adapter.model.session

    def measure(payload, config, scene):
        began = perf_counter_ns()
        image = decode(payload)
        if image.shape[:2] != (scene["height"], scene["width"]):
            raise ValueError("Composite annotation dimensions differ from the working raster")
        trace = {}

        def detect(raster):
            rows, statistics = models.detect_profiled(raster, config)
            trace.update(statistics)
            return rows

        inference = recognize_image(image, gallery, SimpleNamespace(detect=detect), embedder, matcher)
        ok, jpg = cv2.imencode(".jpg", annotate_faces(image, inference["results"]))
        if not ok:
            raise RuntimeError("Could not encode annotated group")
        # Exercise normal rendering/data operations outside the transport boundary.
        json.dumps({"results": inference["results"], "jpeg": base64.b64encode(jpg).decode("ascii"),
                    "sha256": hashlib.sha256(payload).hexdigest()})
        return (perf_counter_ns()-began)/1e6, inference["results"], trace

    for config in variants.values():
        measure(payloads[0], config, records[0])
    rng = random.Random(927)
    for index, (payload, scene) in enumerate(zip(payloads, records), 1):
        order = list(variants)
        rng.shuffle(order)
        for key in order:
            ms, predictions, telemetry = measure(payload, variants[key], scene)
            elapsed[key].append(ms)
            calls[key] += telemetry["calls"]
            count[key].update(outcomes(scene["faces"], predictions, aliases))
        print(f"Composite {index}/10", flush=True)
    write(output, {"protocol": "direct application pipeline, no HTTP/multipart; decode, detect, align, embed, match, draw, encode, hash and JSON",
                   "input_sha256": [hashlib.sha256(payload).hexdigest() for payload in payloads],
                   "gallery_size": 50, "gallery_vector_matrix_sha256": gallery_hash,
                   "adaface_batch_cap": embedder.max_batch_size,
                   "session_reused": initial_state is models.adapter.model.session,
                   "shared_process_peak_bytes": peak_rss_bytes(), "environment": environment(),
                   "results": {key: {**count[key], "calls": calls[key],
                                     "latency": describe_ms(elapsed[key])} for key in variants}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", default=["single", "640+1280", "1280+1600",
                         "tile640-25", "full+640-25", "full+1024-25", "adaptive"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output")
    run(args.output, args.strategies)
