"""Benchmark FaceFind API scheduling with a real generic detector and no face inference."""
from argparse import ArgumentParser
import asyncio
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from api.runtime import RuntimeSettings
from app import app
from scripts.evaluation.benchmark_phase3 import get_peak
from scripts.evaluation.phase7_data import digest, read
from scripts.evaluation.phase7_study import MODEL_SHA
from video_tracking.neural import NanoDet
from video_tracking.video import Frame
from visual_quality.artifacts import save_json


BOUNDARY = b"facefind-phase9"


def multipart(data):
    return (b"--" + BOUNDARY + b'\r\nContent-Disposition: form-data; name="file"; filename="fixture.png"'
            b"\r\nContent-Type: image/png\r\n\r\n" + data + b"\r\n--" + BOUNDARY + b"--\r\n")


async def exchange(method, path, data=None, *, disconnect=False):
    headers = [(b"host", b"127.0.0.1")]
    if data is not None:
        headers.extend(((b"content-type", b"multipart/form-data; boundary="+BOUNDARY),
                        (b"content-length", str(len(data)).encode())))
    messages = []
    chunks = iter([data[i:i+65536] for i in range(0, len(data), 65536)] if data else [b""])
    remaining = len(data or b"")

    async def receive():
        nonlocal remaining
        chunk = next(chunks, None)
        if chunk is None:
            if disconnect:
                return {"type": "http.disconnect"}
            await asyncio.Future()
        remaining -= len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": bool(remaining) or disconnect}

    async def send(message):
        messages.append(message)

    await app({"type": "http", "method": method, "path": path, "scheme": "http", "headers": headers,
               "query_string": b"", "http_version": "1.1", "server": ("127.0.0.1", 80),
               "asgi": {"spec_version": "2.4"}}, receive, send)
    start = messages[0]
    reply = b"".join(message.get("body", b"") for message in messages[1:])
    return start["status"], dict(start["headers"]), json.loads(reply) if reply else None


def distribution(values):
    return {"p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95))}


def setup(application, _):
    state = application.state
    state.active_pipeline_id = "yunet_sface"
    state.pipeline_bundles["yunet_sface"] = {}
    state.gallery = {"names": ["fixture"], "pipeline_id": "yunet_sface", "revision": "phase9"}
    state.detector = state.embedder = state.matcher = SimpleNamespace()


async def measure(assets, checkpoint, destination):
    if digest(checkpoint) != MODEL_SHA:
        raise ValueError("Unexpected NanoDet checkpoint")
    manifest = read(assets/"manifest.json")
    source = [clip["frames"][0] for clip in manifest["clips"][:6]]
    bodies = []
    for row in source:
        path = assets/row["path"]
        if digest(path) != row["sha256"]:
            raise ValueError("Frozen KITTI source changed")
        bodies.append(multipart(path.read_bytes()))
    cv2.setNumThreads(2)
    detector = NanoDet(checkpoint, classes=("car",))
    traces = []

    def generic(image, *_):
        rows = detector.detect(detector.preprocess(Frame(0, 0., "fixture", image)))
        traces.append(sha256(repr(rows).encode()).hexdigest())
        return {"results": [], "face_count": 0, "timings_ms": {}}

    records, outcomes = [], {}
    with patch("app.initialize_pipeline", setup), patch("api.routes.recognize_image", generic):
        async with app.router.lifespan_context(app):
            await exchange("POST", "/api/analyze", bodies[0])
            for block, body in enumerate(bodies):
                modes = ["inline", "worker"]
                Random(9009+block).shuffle(modes)
                outcomes[block] = {}
                for mode in modes:
                    app.state.runtime_settings = RuntimeSettings(mode)
                    traces.clear()
                    start = perf_counter()

                    async def timed(method, path, offset, payload=None):
                        arrival = start+offset
                        await asyncio.sleep(max(0., arrival-perf_counter()))
                        entered = perf_counter()
                        status, headers, result = await exchange(method, path, payload)
                        end = perf_counter()
                        queue = headers.get(b"server-timing", b"")
                        return {"status": status, "elapsed_ms": (end-arrival)*1000,
                                "dispatch_ms": (entered-arrival)*1000,
                                "queue_ms": float(queue.split(b"dur=")[1]) if queue else None,
                                "finished": end, "body": result}

                    posts = [timed("POST", "/api/analyze", offset, body) for offset in (0., .01, .02)]
                    probes = [timed("GET", "/api/health", offset) for offset in (.03, .08, .13)]
                    replies = await asyncio.gather(*posts, *probes)
                    signatures = []
                    for reply in replies[:3]:
                        row = reply.pop("body")
                        signatures.append(sha256(repr([row[k] for k in ("image_sha256", "recognition_rules",
                                                                        "face_count", "summary", "results",
                                                                        "annotated_image")]).encode()).hexdigest())
                    outcomes[block][mode] = {"api_responses": signatures, "generic_detector": list(traces)}
                    elapsed = max(r["finished"] for r in replies[:3])-start
                    records.append({"block": block, "mode": mode, "analysis": [
                        {key: row[key] for key in ("status", "elapsed_ms", "dispatch_ms", "queue_ms")}
                        for row in replies[:3]], "health": [
                        {key: row[key] for key in ("status", "elapsed_ms", "dispatch_ms")}
                        for row in replies[3:]], "analysis_wall_seconds": elapsed})
    stats = {}
    for mode in ("inline", "worker"):
        blocks = [row for row in records if row["mode"] == mode]
        analysis = [sample for row in blocks for sample in row["analysis"]]
        health = [sample for row in blocks for sample in row["health"]]
        stats[mode] = {"analysis_latency": distribution([r["elapsed_ms"] for r in analysis]),
                       "health_latency": distribution([r["elapsed_ms"] for r in health]),
                       "queue": distribution([r["queue_ms"] for r in analysis]),
                       "health_dispatch": distribution([r["dispatch_ms"] for r in health]),
                       "analysis_per_second": len(analysis)/sum(row["analysis_wall_seconds"] for row in blocks),
                       "analysis_count": len(analysis), "health_count": len(health),
                       "errors": sum(r["status"] != 200 for r in [*analysis,*health])}
    a, b = stats["inline"], stats["worker"]
    parity = all(row["inline"] == row["worker"] for row in outcomes.values())
    gates = {"exact_outcomes": parity, "no_errors": not (a["errors"] or b["errors"]),
             "health_p95_reduction_at_least_25pct": b["health_latency"]["p95_ms"] <= .75*a["health_latency"]["p95_ms"],
             "analysis_p95_within_10pct": b["analysis_latency"]["p95_ms"] <= 1.1*a["analysis_latency"]["p95_ms"],
             "analysis_throughput_within_10pct": b["analysis_per_second"] >= .9*a["analysis_per_second"]}
    save_json(destination, {"schema": 1, "protocol": digest("docs/research/phase9-protocol.md"), "generic_checkpoint": MODEL_SHA,
                            "cohort": [row["sha256"] for row in source], "summary": stats, "blocks": records,
                            "process_peak_bytes_shared_modes": get_peak(), "observed_gates": gates,
                            "scope": "local ASGI normal uploads; native NanoDet stub in real analysis route; no face inference"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("assets", "checkpoint", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    asyncio.run(measure(args.assets, args.checkpoint, args.destination))
