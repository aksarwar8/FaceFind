"""Offline frame scheduling, detector and tracker orchestration."""
from collections import Counter
from contextlib import ExitStack
from time import perf_counter_ns

from .motion import CameraMotion
from .temporal import TemporalClasses
from .tracker import Tracker, TrackerConfig
from .video import AnnotatedVideo, VideoLimits, VideoReader


def process_video(path, detector, *, config=TrackerConfig(), limits=VideoLimits(),
                  interval=1, annotated_path=None, observer=None, camera=False, temporal=None,
                  tracker_factory=None):
    """Use one frame at a time. A new tracker and ID namespace start per call."""
    if type(interval) is not int or not 1 <= interval <= 1000:
        raise ValueError("Detection interval must be an integer from 1 to 1000")
    if camera and (config.mode not in ("sort", "two_stage") or tracker_factory is not None):
        raise ValueError("Camera compensation requires a local motion tracker")
    motion = CameraMotion() if camera else None
    classes = TemporalClasses(temporal) if temporal else None
    tracker = Tracker(config) if tracker_factory is None else None
    prior_boxes = []
    motion_counts = Counter()
    status = Counter()
    totals = Counter()
    frames = calls = 0
    first_size = last_size = None
    with ExitStack() as stack:
        video = stack.enter_context(VideoReader(path,limits))
        if tracker_factory is not None:
            tracker = tracker_factory(config, video.effective_fps)
        sink = stack.enter_context(AnnotatedVideo(annotated_path,video.effective_fps)) if annotated_path else None
        source = iter(video)
        while True:
            started = perf_counter_ns()
            try:
                frame = next(source)
            except StopIteration:
                totals["decode"] += (perf_counter_ns()-started)/1e6
                break
            after_decode = perf_counter_ns()
            observations = None
            prep = detect = 0.0
            if frame.index % interval == 0:
                prepared = detector.preprocess(frame)
                after_preprocess = perf_counter_ns()
                observations = detector.detect(prepared)
                after_detector = perf_counter_ns()
                prep = (after_preprocess-after_decode)/1e6
                detect = (after_detector-after_preprocess)/1e6
                calls += 1
            tracking_started = perf_counter_ns()
            tracker_started = tracking_started
            if motion:
                boxes = [d.box for d in observations] if observations is not None else prior_boxes
                estimate = motion.step(frame.image, boxes)
                motion_counts[estimate.reason] += 1
                tracker_started = perf_counter_ns()
                results = tracker.step(frame.timestamp, observations, camera_transform=estimate.matrix)
                prior_boxes = [row.box for row in results]
            else:
                results = tracker.step(frame.timestamp, observations)
            after_tracking = perf_counter_ns()
            if classes:
                active = tracker.active_ids | {row.track_id for row in results}
                results = classes.step(results, active)
            after_temporal = perf_counter_ns()
            frames += 1
            status["observed"] += sum(row.observed for row in results)
            status["predicted"] += sum(not row.observed for row in results)
            status[frame.time_source] += 1
            last_size = (frame.image.shape[1],frame.image.shape[0])
            first_size = first_size or last_size
            finished = perf_counter_ns()
            event = {"decode":(after_decode-started)/1e6,"preprocess":prep,"detector":detect,
                     "tracker":(after_tracking-tracker_started)/1e6,"analytics":(finished-after_temporal)/1e6,
                     "wall":(finished-started)/1e6}
            if motion:
                event["camera_motion"] = (tracker_started-tracking_started)/1e6
            if classes:
                event["temporal"] = (after_temporal-after_tracking)/1e6
            event["residual"] = event["wall"]-sum(value for key,value in event.items() if key!="wall")
            totals.update(event)
            if motion:
                event["camera_applied"] = int(estimate.matrix is not None)
            if observations is not None:
                stages = getattr(detector, "last_timings_ms", {})
                # Detector stage timings are a breakdown of the existing detector span.
                totals.update(stages)
                event.update(stages)
            if sink:
                writing = perf_counter_ns()
                sink.write(frame,results,calls)
                totals["annotation"] += (perf_counter_ns()-writing)/1e6
            if observer:
                observer(frame,observations,results,event)
        if not frames and video.stop_reason not in ("frame_limit","duration_limit"):
            raise ValueError(f"Video produced no valid frames ({video.stop_reason})")
        metadata = {"source_fps":video.source_fps,"effective_fps":video.effective_fps,
                    "reported_size":(video.width,video.height),"first_decoded_size":first_size,
                    "last_decoded_size":last_size,"declared_frames":video.declared_frames,
                    "bad_frames":video.bad,"stop_reason":video.stop_reason}
    if motion:
        metadata["camera_motion_counts"] = dict(motion_counts)
    if hasattr(detector, "initialization_ms"):
        metadata["detector_initialization_ms"] = detector.initialization_ms
    return {**metadata,"frames":frames,"detector_calls":calls,"interval":interval,"counts":dict(status),
            "temporary_ids_allocated":tracker.next_id-1,"tracks_expired":tracker.removed,
            "peak_active":tracker.peak_active,"core_timing_ms":dict(totals),
            "processing_fps":1000*frames/totals["wall"] if frames else None}
