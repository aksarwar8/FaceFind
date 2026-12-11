"""Extract and score the frozen Phase 7 external KITTI panel."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from gzip import compress, decompress
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns
from zipfile import ZipFile

import cv2
import numpy as np

from object_postprocessing.suppression import Config, suppress
from scripts.evaluation.benchmark_phase3 import get_peak
from scripts.evaluation.phase7_data import ARCHIVES, SEQMAP, SEQUENCES, digest, read, window
from scripts.evaluation.phase7_metrics import (bootstrap_weights, calibration_summary, detection_deltas,
                                               detection_summary, labels_for_window, outcome)
from scripts.evaluation.phase7_tracking import (ARMS, build_tracker, evaluator, live_step, replay,
                                                sequence_scores, summarize)
from video_tracking.motion import CameraMotion
from video_tracking.neural import NanoDet
from video_tracking.tracker import Detection
from video_tracking.video import Frame
from visual_quality.artifacts import canonical_bytes, load_frozen, save_json
from visual_quality.calibration import calibrate
from visual_quality.dataset import degrade
from visual_quality.features import quality_features
from visual_quality.models import as_logits, predict_logits


RESEARCH = Path("docs/research")
PROTOCOL = RESEARCH/"phase7-protocol.md"
PHASE5 = RESEARCH/"phase5/frozen.json"
PHASE6 = RESEARCH/"phase6/frozen.json"
MODEL_SHA = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
BASELINE = Config("native", .10, .60)
CONDITIONS = ("clean", "clean_panel", "motion", "jpeg", "underexposure")
CORRUPTIONS = CONDITIONS[2:]
GENUINE_SLICES = ("car_occlusion_present", "car_occlusion_absent")


def options():
    prior = read(PHASE6)["arms"]
    if Config(**prior["A"]) != BASELINE:
        raise ValueError("Unexpected Phase 6 baseline")
    return {"A": BASELINE, "B": Config(**prior["B"]),
            "I": Config(**prior["I"]), "I_floor_matched": replace(Config(**prior["I"]), floor=.10)}


def manifest_from(root):
    manifest = read(root/"manifest.json")
    if (manifest["schema"] != 1 or manifest["fps"] != 10
            or [clip["sequence"] for clip in manifest["clips"]] != list(SEQUENCES)):
        raise ValueError("Unexpected phase 7 manifest")
    for name, (_, checksum) in ARCHIVES.items():
        if digest(root/name) != checksum:
            raise ValueError(f"Unexpected digest for {name}")
    with ZipFile(root/"devkit.zip") as archive:
        rows = [line.split() for line in archive.read(SEQMAP).decode().splitlines()]
    windows = {seq: list(window(int(start), int(stop))) for seq, _, start, stop in
               (row for row in rows if len(row) == 4)}
    for clip in manifest["clips"]:
        seq = clip["sequence"]
        frames = clip["frames"]
        indices = [row["index"] for row in frames]
        if (indices != windows[seq]
                or any(row["path"] != f"training/image_02/{seq}/{row['index']:06d}.png" for row in frames)
                or clip["label"] != f"training/label_02/{seq}.txt"):
            raise ValueError(f"Unexpected frame manifest for sequence {seq}")
    return manifest


def bindings(root):
    files = (PROTOCOL, PHASE5, PHASE6)
    return {"manifest_sha256": digest(root/"manifest.json"), "model_sha256": MODEL_SHA,
            "frozen_sha256": {file.as_posix(): digest(file) for file in files}}


def decode(root, row, *, verify):
    path = root/row["path"]
    blob = path.read_bytes()
    if verify and sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"Raster checksum failed for {row['path']}")
    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) > 4096:
        raise ValueError(f"Invalid KITTI raster at {row['path']}")
    return image


def native_detections(boxes, scores):
    selection = suppress(boxes, scores, np.full(len(scores), "car"), BASELINE)
    return [Detection(tuple(boxes[i]), float(score), (("car", float(score)),))
            for i, score in zip(selection.indices, selection.scores, strict=True)]


def probability_scores(raster, observations, frozen):
    start = perf_counter_ns()
    _, features = quality_features(raster, observations)
    feature_ms = (perf_counter_ns()-start)/1e6
    start = perf_counter_ns()
    raw = np.array([det.score for det in observations])
    name = frozen["selected"]
    learned = frozen["models"][name]
    x = np.asarray([[row[feature] for feature in learned["features"]] for row in features])
    probability = (calibrate(frozen["calibration"][name]["platt"], predict_logits(learned, x))
                   if len(x) else np.empty(0))
    recalibrated = calibrate(frozen["calibration"]["raw"]["platt"], as_logits(raw))
    model_ms = (perf_counter_ns()-start)/1e6
    return np.column_stack((raw, recalibrated, probability)), feature_ms, model_ms


def extract_frame(model, raster, offset, frozen):
    prepared, mapping = model.preprocess(Frame(offset, offset/10, "kitti", raster))
    heads = model.infer_heads(prepared)
    boxes, scores = model.decode_candidates(heads, mapping, confidence=.05)
    scores = scores[:, 0]
    observations = native_detections(boxes, scores)
    direct = model.decode(heads, mapping)
    if (len(direct) != len(observations) or not np.allclose([d.box for d in direct], [d.box for d in observations],
                                                         atol=1e-6, rtol=0)
            or [d.score for d in observations] != [d.score for d in direct]):
        raise ValueError("Cached Phase 6 A disagrees with native NanoDet")
    probabilities, feature_ms, model_ms = probability_scores(raster, observations, frozen)
    row = {"boxes": boxes.tolist(), "scores": scores.tolist(),
           "probabilities": probabilities.tolist()}
    return row, observations, (feature_ms, model_ms, len(observations))


def distribution(samples):
    p50, p95 = np.percentile(samples, (50, 95))
    return {"samples": len(samples), "p50_ms": float(p50), "p95_ms": float(p95)}


def make_model(path):
    if digest(path) != MODEL_SHA:
        raise ValueError("NanoDet checkpoint SHA-256 mismatch")
    cv2.setNumThreads(2)
    return NanoDet(path, classes=("car",))


def extract(root, checkpoint, dest):
    manifest = manifest_from(root)
    inputs = bindings(root)
    model = make_model(checkpoint)
    frozen = load_frozen(PHASE5)
    dest.mkdir(parents=True, exist_ok=False)
    feature_time, model_time, files = [], [], {}
    for clip in manifest["clips"]:
        seq = clip["sequence"]
        camera = CameraMotion()
        cv2.setRNGSeed(7072)
        rows = []
        for offset, frame in enumerate(clip["frames"]):
            image = decode(root, frame, verify=True)
            row, dets, (feature_ms, model_ms, count) = extract_frame(model, image, offset, frozen)
            feature_time.append(feature_ms)
            if count:
                model_time.append(model_ms/count)
            motion = camera.step(image, [det.box for det in dets])
            row["motion"] = {"reason": motion.reason, "matrix": (
                None if motion.matrix is None else motion.matrix.tolist())}
            variants = {}
            if offset % 10 == 0:
                for kind in CORRUPTIONS:
                    variant, params = degrade(image, kind, 3, f"{seq}/{frame['index']}")
                    variant_row, _, _ = extract_frame(model, variant, offset, frozen)
                    variants[kind] = {**variant_row, "parameters": params,
                                      "raster_sha256": sha256(variant.tobytes()).hexdigest()}
            rows.append({"index": frame["index"], "clean": row, "variants": variants})
        path = dest/f"{seq}.json.gz"
        with path.open("xb") as stream:
            stream.write(compress(canonical_bytes(rows), mtime=0))
        files[path.name] = digest(path)
        print(f"Extracted {seq} ({len(rows)} frames)", flush=True)
    if bindings(root) != inputs:
        raise ValueError("Frozen inputs changed during extraction")
    save_json(dest/"cache.json", {"inputs": inputs, "files": files})
    save_json(dest/"extraction-timing.json",
              {"features": distribution(feature_time), "probability_ms_per_detection": distribution(model_time),
               "process_peak_bytes": get_peak(), "opencv_threads": cv2.getNumThreads()})


def parse_sensor(raw, indices):
    rows = raw.decode("ascii").splitlines()
    speeds = []
    for idx in indices:
        fields = list(map(float, rows[idx].split()))
        speeds.append(np.hypot(fields[6], fields[7]))
    values = np.asarray(speeds)
    if not np.isfinite(values).all():
        raise ValueError("Invalid KITTI OXTS speeds")
    static = float(np.mean(values <= .5))
    moving = float(np.mean(values >= 2))
    return {"motion": "stationary" if static >= .9 else "moving" if moving >= .9 else "mixed",
            "stationary_fraction": static, "moving_fraction": moving, "median_speed_mps": float(np.median(values))}


def score_frame(row, labels, arms, stats, probabilities):
    boxes, scores = np.asarray(row["boxes"]).reshape(-1, 4), np.asarray(row["scores"])
    classes = np.full(len(scores), "car")
    for arm, config in arms.items():
        choice = suppress(boxes, scores, classes, config)
        correctness, counts = outcome(boxes[choice.indices], choice.scores, labels)
        stats[arm].update(counts)
        if arm == "A":
            keep = correctness >= 0
            probabilities.append(np.column_stack(
                (correctness[keep], np.asarray(row["probabilities"]).reshape(-1, 3)[keep])))


def score(root, cached, checkout, dest):
    import json

    manifest = manifest_from(root)
    index = read(cached/"cache.json")
    if index["inputs"] != bindings(root):
        raise ValueError("Phase 7 cache was made with different frozen inputs")
    config = options()
    dataset, metrics = evaluator(checkout)
    detect = {name: {arm: [] for arm in config} for name in CONDITIONS}
    calibration = {name: [] for name in (*CONDITIONS, *GENUINE_SLICES)}
    tracks = {arm: [] for arm in ARMS}
    metadata = []
    with ZipFile(root/"labels.zip") as labels, ZipFile(root/"oxts.zip") as sensors:
        for clip in manifest["clips"]:
            seq = clip["sequence"]
            indices = [frame["index"] for frame in clip["frames"]]
            path = cached/f"{seq}.json.gz"
            if digest(path) != index["files"][path.name]:
                raise ValueError(f"Corrupt Phase 7 cache for {seq}")
            rows = json.loads(decompress(path.read_bytes()))
            raw = labels.read(clip["label"])
            if [row["index"] for row in rows] != indices or sha256(raw).hexdigest() != clip["label_sha256"]:
                raise ValueError(f"Sequence alignment failed for {seq}")
            truth = labels_for_window(raw, indices[0], len(indices))
            meta = parse_sensor(sensors.read(f"training/oxts/{seq}.txt"), indices)
            metadata.append({"sequence": seq, "frames": len(rows), "start": indices[0], **meta,
                             "camera_fit_counts": dict(Counter(row["clean"]["motion"]["reason"] for row in rows))})
            sequence_counts = {name: {arm: Counter() for arm in config} for name in CONDITIONS}
            probabilities = {name: [] for name in calibration}
            for i, (row, labels_at_frame) in enumerate(zip(rows, truth, strict=True)):
                expected = set(CORRUPTIONS) if i % 10 == 0 else set()
                if set(row["variants"]) != expected:
                    raise ValueError(f"Corruption alignment failed for {seq}/{i}")
                conditions = {"clean": row["clean"], **row["variants"]}
                if expected:
                    conditions["clean_panel"] = row["clean"]
                for name, condition in conditions.items():
                    score_frame(condition, labels_at_frame, config, sequence_counts[name], probabilities[name])
                occluded = any(label["category"] == "Car" and label["occlusion"] in (1, 2)
                               for label in labels_at_frame)
                stratum = "car_occlusion_present" if occluded else "car_occlusion_absent"
                probabilities[stratum].append(probabilities["clean"][-1])
            for name in CONDITIONS:
                for arm in config:
                    detect[name][arm].append(sequence_counts[name][arm])
            for name, parts in probabilities.items():
                calibration[name].append(np.concatenate(parts) if parts else np.empty((0, 4)))
            clean = [row["clean"] for row in rows]
            observations = [native_detections(np.asarray(row["boxes"]).reshape(-1, 4), np.asarray(row["scores"]))
                            for row in clean]
            for arm in ARMS:
                outputs = replay(clean, observations, arm)
                tracks[arm].append(sequence_scores(dataset, metrics, seq, truth, outputs))
    weights = bootstrap_weights(len(metadata))
    detection = {}
    for name, arms in detect.items():
        detection[name] = {"arms": {}, "paired_vs_A": {}, "paired_vs_clean_panel": {}}
        for arm, rows in arms.items():
            pooled = Counter()
            for counts in rows:
                pooled.update(counts)
            detection[name]["arms"][arm] = detection_summary(pooled)
            if arm != "A":
                detection[name]["paired_vs_A"][arm] = detection_deltas(arms["A"], rows, weights)
            if name in CORRUPTIONS:
                detection[name]["paired_vs_clean_panel"][arm] = detection_deltas(detect["clean_panel"][arm],
                                                                                 rows, weights)
    save_json(dest, {"schema": 1, "inputs": index["inputs"], "sequence_metadata": metadata,
                     "detection": detection, "tracking": summarize(metrics, tracks, metadata, weights),
                     "calibration": {name: calibration_summary(rows, weights, resample_ranks=name == "clean")
                                     for name, rows in calibration.items()}})


def runtime(root, checkpoint, dest):
    manifest = manifest_from(root)
    model = make_model(checkpoint)
    for clip in manifest["clips"]:
        for row in clip["frames"][:12]:
            if digest(root/row["path"]) != row["sha256"]:
                raise ValueError(f"Runtime raster checksum failed for {row['path']}")
    for i, row in enumerate(manifest["clips"][0]["frames"][:3]):
        model.detect(model.preprocess(Frame(i, i/10, "kitti", decode(root, row, verify=True))))
    timings = {arm: [] for arm in ARMS}
    outcomes = {arm: [] for arm in ARMS}
    for repeat in range(2):
        jobs = [(clip, arm) for clip in manifest["clips"] for arm in ARMS]
        Random(7073+repeat).shuffle(jobs)
        for clip, arm in jobs:
            tracker, interval, camera_enabled = build_tracker(arm)
            camera = CameraMotion() if camera_enabled else None
            prior, calls = [], 0
            elapsed = []
            for i, frame in enumerate(clip["frames"][:12]):
                start = perf_counter_ns()
                image = decode(root, frame, verify=False)
                detections = None
                if i % interval == 0:
                    detections = model.detect(model.preprocess(Frame(i, i/10, "kitti", image)))
                    calls += 1
                outputs, _ = live_step(tracker, camera, i, image, detections, prior)
                prior = [track.box for track in outputs]
                elapsed.append((perf_counter_ns()-start)/1e6)
            timings[arm].extend(elapsed)
            outcomes[arm].append({"sequence": clip["sequence"], "repeat": repeat,
                                  "calls": calls, "frames": len(elapsed), "wall_ms": sum(elapsed)})
        print(f"Completed tracking timing block {repeat+1}/2", flush=True)
    save_json(dest, {"scope": "PNG bytes and decode, detector when scheduled, tracker, optional camera",
                     "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                     "processor": platform.processor(), "opencv_threads": cv2.getNumThreads(),
                                     "packages": {name: version(name) for name in
                                                  ("numpy", "scipy", "opencv-contrib-python", "requests")}},
                     "process_peak_bytes": get_peak(), "inputs": bindings(root),
                     "arms": {arm: {**distribution(values),
                                    "processing_fps": len(values)*1000/sum(values),
                                    "calls": sum(row["calls"] for row in outcomes[arm]), "runs": outcomes[arm]}
                              for arm, values in timings.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action, args in ((extract, ("root", "checkpoint", "dest")),
                         (score, ("root", "cached", "checkout", "dest")),
                         (runtime, ("root", "checkpoint", "dest"))):
        command = sub.add_parser(action.__name__)
        for arg in args:
            command.add_argument(arg, type=Path)
        command.set_defaults(action=action)
    kwargs = vars(parser.parse_args())
    action = kwargs.pop("action")
    kwargs.pop("command")
    action(**kwargs)
