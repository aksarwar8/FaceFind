"""Run anonymous tracking on a local video."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
from pathlib import Path

from .bytetrack import ByteTrack
from .detector import GreenComponents, JsonlDetections
from .neural import NanoDet, VEHICLES
from .runner import process_video
from .temporal import TemporalConfig
from .tracker import TrackerConfig
from .video import VideoLimits


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--detector", choices=("green-components", "jsonl", "nanodet"), required=True)
    parser.add_argument("--detections", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--classes", action="append", help="Allowed NanoDet COCO object category. Repeat per category.")
    parser.add_argument("--confidence", type=float, help="Detector floor before tracker confidence gates.")
    parser.add_argument("--tracker", choices=("framewise","greedy","hungarian","sort","two_stage","bytetrack"), default="greedy")
    parser.add_argument("--high-score", type=float, default=.65)
    parser.add_argument("--low-score", type=float, default=.25)
    parser.add_argument("--interval", type=int, default=1)
    parser.add_argument("--iou", type=float, default=.20)
    parser.add_argument("--max-age", type=float, default=.40)
    parser.add_argument("--min-hits", type=int, default=2)
    parser.add_argument("--motion-sigma", type=float, default=65)
    parser.add_argument("--max-frames", type=int, default=10_000)
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--max-edge", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=8_388_608)
    parser.add_argument("--fallback-fps", type=float, default=25)
    parser.add_argument("--annotated", type=Path)
    parser.add_argument("--camera-motion", action="store_true")
    parser.add_argument("--temporal", choices=("latest", "majority", "ema", "weighted"))
    parser.add_argument("--class-window", type=int, default=5)
    parser.add_argument("--class-alpha", type=float, default=.35)
    parser.add_argument("--class-minimum", type=int, default=1)
    parser.add_argument("--class-threshold", type=float, default=0.)
    args = parser.parse_args()
    if (args.detector == "jsonl") != bool(args.detections):
        parser.error("Supply --detections for the JSONL detector only")
    if (args.detector == "nanodet") != bool(args.checkpoint):
        parser.error("Supply --checkpoint for the NanoDet detector only")
    if args.detector != "nanodet" and (args.classes or args.confidence is not None):
        parser.error("Class allowlist and detector confidence require NanoDet")
    try:
        canonical = args.tracker == "bytetrack"
        if canonical and args.temporal:
            raise ValueError("Temporal category evidence is available with local trackers")
        settings = TrackerConfig(mode="greedy" if canonical else args.tracker,iou=args.iou,max_age=args.max_age,
                                 high_score=args.high_score, low_score=args.low_score,
                                 minimum_hits=args.min_hits,motion_sigma=args.motion_sigma)
        limits = VideoLimits(args.max_frames,args.max_seconds,args.max_edge,args.max_pixels,args.fallback_fps)
        if args.detector == "nanodet":
            source = nullcontext(NanoDet(args.checkpoint, classes=args.classes or VEHICLES,
                                        confidence=.10 if args.confidence is None else args.confidence))
        else:
            source = JsonlDetections(args.detections) if args.detections else nullcontext(GreenComponents())
        temporal = (TemporalConfig(args.temporal, args.class_window, args.class_alpha,
                                   args.class_minimum, args.class_threshold) if args.temporal else None)
        with source as detector:
            summary = process_video(args.video,detector,config=settings,limits=limits,
                                    interval=args.interval,annotated_path=args.annotated,
                                    camera=args.camera_motion,temporal=temporal,
                                    tracker_factory=ByteTrack if canonical else None)
        print(json.dumps(summary,indent=2,allow_nan=False))
        if summary["stop_reason"] in ("early_decode_stop","bad_frame_limit"):
            return 2
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
