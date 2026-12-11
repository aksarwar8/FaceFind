"""Profile the real loopback API with the saved LFW-derived group cohort.

Run as a module using the combined, pinned environment. Reports contain only
aggregate or synthetic case identifiers and hashes, never uploaded data.
"""
from argparse import ArgumentParser
from asyncio import Lock
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import wraps
import hashlib
import http.client
import json
import os
from pathlib import Path
import statistics
import threading
from time import perf_counter_ns, sleep
from unittest.mock import patch

import cv2
import fastapi.routing
import onnxruntime as ort
from starlette.responses import JSONResponse
import uvicorn

import app as application
from api.upload_route import BoundedMultipart
from face_engine.timing import capture, span, summarize
from insightface.model_zoo import scrfd
from scripts.evaluation.compare_facefind_e2e import greedy_match
from scripts.evaluation.phase1_common import (
    SOURCE, assert_pins, describe_ms, elapsed_ms, environment, lfw_path, peak_rss_bytes, read, write,
)


class TimedLock(Lock):
    async def acquire(self):
        with span("post_lock_wait"):
            return await super().acquire()


def timed(function, name):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with span(name):
            return function(*args, **kwargs)
    return wrapped


def timed_async(function, name):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        with span(name):
            return await function(*args, **kwargs)
    return wrapped


class ProfileApp:
    def __init__(self, app, enabled):
        self.app = app
        self.enabled = enabled
        self.requests = {}
        self.ready = threading.Condition()

    def collect(self, token):
        if not self.enabled:
            return None
        with self.ready:
            if not self.ready.wait_for(lambda: token in self.requests, timeout=10):
                raise RuntimeError("API request completed without its timing trace")
            return self.requests.pop(token)

    async def __call__(self, scope, receive, send):
        if not self.enabled or scope.get("path") != "/api/analyze":
            return await self.app(scope, receive, send)
        key = dict(scope["headers"])[b"x-benchmark-request"]

        async def receive_body():
            with span("asgi_receive"):
                return await receive()

        async def send_response(message):
            with span("asgi_send"):
                await send(message)

        with capture() as records, span("request"):
            await self.app(scope, receive_body, send_response)
        result = summarize(records)
        with self.ready:
            self.requests[key.decode()] = result
            self.ready.notify_all()


def instrumentation(stack):
    stack.enter_context(patch.object(application, "Lock", TimedLock))
    stack.enter_context(patch.object(BoundedMultipart, "parse", timed_async(BoundedMultipart.parse, "multipart")))
    stack.enter_context(patch.object(fastapi.routing, "serialize_response",
                                     timed_async(fastapi.routing.serialize_response, "response_schema_serialization")))
    stack.enter_context(patch.object(JSONResponse, "render", timed(JSONResponse.render, "json_render")))
    for method, label in (("detect", "scrfd_adapter"), ("_prepare_input_blob", "detector_blob"),
                          ("nms", "detector_nms")):
        stack.enter_context(patch.object(scrfd.SCRFD, method, timed(getattr(scrfd.SCRFD, method), label)))
    stack.enter_context(patch.object(scrfd, "distance2bbox", timed(scrfd.distance2bbox, "detector_box_decode")))
    stack.enter_context(patch.object(scrfd, "distance2kps", timed(scrfd.distance2kps, "detector_landmark_decode")))
    run = ort.InferenceSession.run

    def measured_run(session, *args, **kwargs):
        detector = len(session.get_outputs()) == 9
        with span("detector_inference" if detector else "recognizer_session_run"):
            return run(session, *args, **kwargs)

    stack.enter_context(patch.object(ort.InferenceSession, "run", measured_run))


def multipart(files):
    boundary = "facefind-phase1-fixed-boundary"
    body = bytearray()
    for field, filename, content in files:
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
                    f"filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n".encode())
        body.extend(content)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def request(port, path, upload=None, token=""):
    headers = {"X-Benchmark-Request": token}
    if upload:
        headers["Content-Type"] = upload[1]
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    started = perf_counter_ns()
    try:
        connection.request("POST" if upload else "GET", path, upload[0] if upload else None, headers)
        response = connection.getresponse()
        raw = response.read()
        elapsed = elapsed_ms(started, perf_counter_ns())
    finally:
        connection.close()
    if response.status != 200:
        raise RuntimeError(f"{path} returned HTTP {response.status}")
    return elapsed, json.loads(raw)


def cases():
    source = read(SOURCE / "group_source_manifest.json")
    records = read(SOURCE / "group_annotations.json")
    gallery = [(item["identity"], lfw_path(item["gallery_image"]))
               for item in source["donor_manifest"] if item["gallery_image"]]
    aliases = {name: f"reference-{i:02d}" for i, (name, _) in enumerate(gallery)}
    assert len(aliases) == len(gallery) == 50
    ingest = multipart([("files", aliases[name] + ".jpg", disk.read_bytes()) for name, disk in gallery])
    calibration = read(SOURCE / "calibration_results.json")["selected_split"]
    portrait = lfw_path(calibration["known"][0]["gallery"])
    inputs = {"portrait": (portrait, None)}
    for index, row in enumerate(records):
        inputs[f"group-{index:02d}"] = (SOURCE / "group_photos" / Path(row["image"]).name, row)
    return ingest, aliases, inputs


def group_outcome(data, truth, aliases):
    predictions = []
    for row in data["results"]:
        x, y, width, height = row["bbox"]
        predictions.append({**row, "bbox": [x, y, x + width, y + height]})
    matched, missed, extras = greedy_match(truth, predictions)
    counts = {"tp": len(matched), "fn": len(missed), "fp": len(extras),
              "known": sum(bool(f["known"]) for f in truth), "unknown": sum(not f["known"] for f in truth),
              "correct_known": 0, "correct_unknown": 0, "unknown_accepted": 0, "errors": 0}
    for gt, pi, _ in matched:
        face, pred = truth[gt], predictions[pi]
        counts["errors"] += pred["status"] == "error"
        if face["known"]:
            counts["correct_known"] += pred["status"] == "recognised" and pred["identity"] == aliases[face["identity"]]
        else:
            counts["correct_unknown"] += pred["status"] == "unknown"
            counts["unknown_accepted"] += pred["status"] == "recognised"
    return counts


def digest_rows(data):
    rows = data["results"]
    strict = [(r["face_number"], r["bbox"], r["confidence"], r["status"], r["identity"], r.get("conflict_with"))
              for r in rows]
    return hashlib.sha256(json.dumps(strict).encode()).hexdigest()


def run(args):
    assert_pins()
    os.environ["FACEFIND_DEFAULT_PIPELINE"] = "scrfd_adaface"
    config = environment()
    ingest, aliases, case_files = cases()
    test_cases = {key: multipart([("file", "input.jpg", path.read_bytes())])
                  for key, (path, _) in case_files.items()}
    fixed = ["portrait", "group-00", "group-04", "group-08"]
    profiled = ProfileApp(application.app, not args.no_trace)
    observations = []
    with ExitStack() as stack:
        if not args.no_trace:
            instrumentation(stack)
        server = uvicorn.Server(uvicorn.Config(profiled, host="127.0.0.1", port=0,
                                               log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, daemon=True)
        started = perf_counter_ns()
        thread.start()
        try:
            for _ in range(1200):
                if server.started or not thread.is_alive():
                    break
                sleep(.025)
            if not server.started:
                raise RuntimeError("FaceFind server startup failed")
            startup_ms = elapsed_ms(started, perf_counter_ns())
            port = server.servers[0].sockets[0].getsockname()[1]
            _, pipeline = request(port, "/api/pipeline")
            embedder = application.app.state.embedder
            detector = application.app.state.detector.adapter.model
            original_session = embedder.session
            if pipeline["active_pipeline_id"] != "scrfd_adaface":
                raise RuntimeError("Preferred model did not start")
            gallery_ms, built = request(port, "/api/gallery", ingest)
            # Historical group records use the deterministic largest candidate.
            status = request(port, "/api/status")[1]
            if status["pending"]:
                for item in list(status["pending"]):
                    token = item["pending_id"]
                    _, preview = request(port, f"/api/gallery/pending/{token}?interactive=true")
                    candidates = preview["candidates"]
                    index = max(range(len(candidates)), key=lambda i: candidates[i]["bbox"][2] * candidates[i]["bbox"][3])
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                    try:
                        connection.request("POST", "/api/gallery/select",
                                           json.dumps({"pending_id": token, "face_index": index}),
                                           {"Content-Type": "application/json"})
                        result = connection.getresponse()
                        result.read()
                        if result.status != 200:
                            raise RuntimeError("Could not resolve phase 1 gallery review")
                    finally:
                        connection.close()
                status = request(port, "/api/status")[1]
            if status["people_count"] != 50:
                raise RuntimeError(f"Fixed API gallery enrolled {status['people_count']}/50 references")

            def analyze(case, phase, iteration):
                token = f"{case}-{phase}-{iteration}"
                client, data = request(port, "/api/analyze", test_cases[case], token)
                trace = profiled.collect(token)
                stages = data["timings_ms"]
                historical = stages["backend_total"] - sum(stages[k] for k in (
                    "detection", "face_alignment_total", "face_embedding_total",
                    "identity_matching_total", "annotation_and_rendering"))
                accounted_fields = ("gallery_retrieval", "image_decode", "rgb_to_bgr",
                                    "upload_sha256", "response_construction", "duplicate_resolution")
                attributed = sum(trace[k]["inclusive_ms"] for k in accounted_fields) if trace else None
                observations.append({"case": case, "phase": phase, "client_ms": client,
                    "face_count": data["face_count"], "backend_ms": stages["backend_total"],
                    "original_backend_residual_ms": historical,
                    "residual_less_new_spans_ms": historical - attributed if trace else None,
                    "timings": trace, "digest": digest_rows(data)})
                return data

            for case in fixed:
                analyze(case, "first", 0)
            for case in fixed:
                analyze(case, "warmup", 0)
            for iteration in range(args.repetitions):
                for case in fixed:
                    analyze(case, "warm", iteration)
            if args.concurrency:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for iteration in range(args.concurrency):
                        began = perf_counter_ns()
                        first = pool.submit(analyze, "group-04", "concurrent", iteration)
                        second = pool.submit(analyze, "group-08", "concurrent", iteration)
                        health_ms, health = request(port, "/api/health")
                        first.result()
                        second.result()
                        observations.append({"phase": "concurrent_pair", "wall_ms": elapsed_ms(began, perf_counter_ns()),
                                             "health_ms": health_ms, "health_ok": health["engine_initialized"]})
            groups = {}
            if args.groups:
                for key, (_, row) in case_files.items():
                    if row is not None:
                        data = analyze(key, "group_evaluation", 0)
                        if (data["image_width"], data["image_height"]) != (row["width"], row["height"]):
                            raise RuntimeError("Group annotations must match the working image geometry")
                        groups[key] = group_outcome(data, row["faces"], aliases)
            reused = original_session is application.app.state.embedder.session
            session = original_session.get_session_options()
            settings = {"providers": original_session.get_providers(), "detector_providers": detector.session.get_providers(),
                        "intra": session.intra_op_num_threads, "inter": session.inter_op_num_threads,
                        "mode": str(session.execution_mode), "graph": str(session.graph_optimization_level),
                        "batch": getattr(embedder, "max_batch_size", 1),
                        "detector_resolution_sessions": [list(v) for v in detector.resolution_session_input_sizes]}
        finally:
            server.should_exit = True
            thread.join(timeout=30)
    warm = [r for r in observations if r["phase"] == "warm"]
    summed = sum(r["client_ms"] for r in warm)
    return {"environment": config, "settings": settings, "startup_ms": startup_ms, "gallery_upload_ms": gallery_ms,
            "gallery_count": status["people_count"], "model_init_ms": pipeline["model_initialization_ms"],
            "session_reused": reused, "warm_client": describe_ms([r["client_ms"] for r in warm]),
            "warm_backend": describe_ms([r["backend_ms"] for r in warm]),
            "pipeline_faces_per_second": 1000 * sum(r["face_count"] for r in warm) / summed,
            "peak_process_working_set_bytes": peak_rss_bytes(), "request_rows": observations,
            "input_sizes": {k: [case_files[k][0].stat().st_size, hashlib.sha256(v[0]).hexdigest()]
                            for k, v in test_cases.items()}, "groups": groups}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--groups", action="store_true")
    parser.add_argument("--no-trace", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1 or args.concurrency < 0 or args.output.exists():
        parser.error("Use positive repetitions, nonnegative concurrency, and a fresh output")
    result = run(args)
    write(args.output, result)
    print(json.dumps({"warm_client": result["warm_client"], "warm_backend": result["warm_backend"],
                      "faces_per_second": result["pipeline_faces_per_second"]}))


if __name__ == "__main__":
    main()
