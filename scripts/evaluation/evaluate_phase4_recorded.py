"""Score annotated foreground targets on genuine video with cached neural detections."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from video_tracking.association import assign, iou_matrix
from video_tracking.bytetrack import ByteTrack
from video_tracking.detector import JsonlDetections
from video_tracking.runner import process_video
from video_tracking.temporal import TemporalConfig
from .benchmark_phase3 import digest, read, write
from .benchmark_phase4_neural import config


def evaluate(clip, cache, annotation, mode, interval, temporal):
    assessed = 0
    matches = defaultdict(list)
    rows = []

    def observe(frame, detections, tracks, _):
        nonlocal assessed
        sample = annotation["samples"].get(str(frame.index))
        if sample is None:
            return
        width, height = annotation["annotation_raster"]
        scale = (frame.image.shape[1] / width, frame.image.shape[0] / height) * 2
        truth = [tuple(x*s for x, s in zip(box, scale)) for box in sample.values()]
        eligible = [track.box for track in tracks]
        ious = iou_matrix(truth, eligible)
        pairs, _, _ = assign(ious, .50)
        linked = {left: right for left, right in pairs}
        if detections is not None:
            detector_matches, _, _ = assign(iou_matrix(truth, [d.box for d in detections]), .50)
            detector_ids = {left for left, _ in detector_matches}
        else:
            detector_ids = None
        for index, target in enumerate(sample):
            assessed += 1
            matched = tracks[linked[index]] if index in linked else None
            if matched:
                matches[target].append(matched.track_id)
            rows.append({"frame": frame.index, "target": target, "track": matched.track_id if matched else None,
                         "observed": matched.observed if matched else None,
                         "category": matched.category if matched else None,
                         "detector_hit": index in detector_ids if detector_ids is not None else None,
                         "iou": float(ious[index, linked[index]]) if matched else None})

    options = None if mode == "byte" else TemporalConfig(**temporal) if "temporal" in mode else TemporalConfig()
    with JsonlDetections(cache) as detector:
        summary = process_video(clip, detector, config=config(mode), interval=interval,
                                camera="camera" in mode, temporal=options, observer=observe,
                                tracker_factory=ByteTrack if mode == "byte" else None)
    matched = sum(map(len, matches.values()))
    correct = sum(row["category"] == annotation["classes"][row["target"]] for row in rows)
    return {"assessed": assessed, "matched": matched, "target_recall": matched/assessed,
            "target_id_changes": sum(a != b for ids in matches.values() for a, b in zip(ids, ids[1:])),
            "correct_class": correct if options else None,
            "matched_class_accuracy": (correct/matched) if options and matched else None,
            "end_to_end_class_accuracy": (correct/assessed) if options else None,
            "detector_matches": sum(row["detector_hit"] is True for row in rows),
            "detector_opportunities": sum(row["detector_hit"] is not None for row in rows),
            "calls": summary["detector_calls"], "matches": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for path in ("clips", "annotation", "selection", "destination"):
        parser.add_argument(path, type=Path)
    args = parser.parse_args()
    annotation = read(args.annotation)
    temporal = read(args.selection)["selected"]["weighted"]
    clip, cache = (args.clips / ("rush" + suffix) for suffix in (".avi", ".jsonl"))
    arms = [(mode, 1) for mode in ("hungarian", "two_stage", "byte", "sort-camera",
                                  "greedy-temporal", "sort-camera-temporal")]
    arms += [(mode, interval) for mode in ("greedy", "sort") for interval in (1, 2, 3, 5, 10)]
    write(args.destination, {"evidence": "target-only annotation on recorded video; neural cache replay",
                            "annotation_sha256": digest(args.annotation), "clip_sha256": digest(clip),
                            "cache_sha256": digest(cache),
                            "results": {f"{mode}/{interval}": evaluate(clip, cache, annotation, mode, interval, temporal)
                                        for mode, interval in arms}})
