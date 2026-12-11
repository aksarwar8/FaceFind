from pathlib import Path
import subprocess
import sys
from weakref import ref

import cv2
import numpy as np
import pytest

from scripts.evaluation.phase3_metrics import SequenceMetrics, summary
from video_tracking.association import assign, iou_matrix
from video_tracking.detector import GreenComponents, JsonlDetections
from video_tracking.runner import process_video
from video_tracking.tracker import BoxMotion, Detection, Tracker, TrackerConfig, TrackOutput
from video_tracking.video import VideoLimits, VideoReader


BOX=(2,3,22,23)
MOVE=(8,3,28,23)


def pixels():
    return np.zeros((64,72,3),np.uint8)


class Capture:
    def __init__(self, samples=(), pts=(), *, fps=25, declared=None, opened=True):
        self.samples=iter(samples)
        self.pts=iter(pts)
        self.fps=fps
        self.declared=declared
        self.opened=opened
        self.released=False
        self.position=0
        self.reads=0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return {cv2.CAP_PROP_FPS:self.fps, cv2.CAP_PROP_FRAME_COUNT:self.declared or 0,
                cv2.CAP_PROP_FRAME_WIDTH:72,cv2.CAP_PROP_FRAME_HEIGHT:64,
                cv2.CAP_PROP_POS_MSEC:self.position}[prop]

    def read(self):
        self.reads+=1
        try:
            image=next(self.samples)
        except StopIteration:
            return False,None
        self.position=next(self.pts,-1)
        return True,image

    def release(self):
        self.released=True


def capture(tmp_path,monkeypatch,implementation):
    file=tmp_path/"source.avi"
    file.write_bytes(b"RIFF\x00\x00\x00\x00AVI ")
    monkeypatch.setattr("video_tracking.video.cv2.VideoCapture", lambda *args:implementation)
    return file


def test_open_invalid_video_releases_native_capture(tmp_path,monkeypatch):
    fake=Capture(opened=False)
    with pytest.raises(ValueError,match="could not open"):
        with VideoReader(capture(tmp_path,monkeypatch,fake)):
            pass
    assert fake.released


def test_missing_and_remote_paths():
    with pytest.raises(ValueError,match="local"):
        VideoReader("https://example.invalid/test.mp4")
    with pytest.raises(FileNotFoundError):
        VideoReader(Path("missing-phase3-fixture.avi"))


def test_local_playlist_with_renamed_extension_does_not_reach_decoder(tmp_path,monkeypatch):
    impostor=tmp_path/"playlist.mp4"
    impostor.write_text("#EXTM3U\nhttps://example.invalid/remote.ts\n")
    monkeypatch.setattr("video_tracking.video.cv2.VideoCapture", lambda *args: pytest.fail("Decoder called"))
    with pytest.raises(ValueError,match="container"):
        VideoReader(impostor)


def test_timestamp_fallback_metadata_and_eos(tmp_path,monkeypatch):
    fake=Capture([pixels() for _ in range(3)],[0,0,91],fps=float("nan"),declared=3)
    with VideoReader(capture(tmp_path,monkeypatch,fake), VideoLimits(fallback_fps=20)) as video:
        frames=list(video)
        assert video.source_fps is None
        assert video.stop_reason=="eof"
    assert fake.released
    assert [f.index for f in frames]==[0,1,2]
    assert [f.timestamp for f in frames]==pytest.approx([0,.05,.091])
    assert [f.time_source for f in frames]==["decoder","fps_fallback","decoder"]


@pytest.mark.parametrize("limit,reason,indices",[
    (VideoLimits(max_frames=2),"frame_limit",[0,1]),
    (VideoLimits(max_seconds=.06),"duration_limit",[0,1]),
])
def test_limits(tmp_path,monkeypatch,limit,reason,indices):
    fake=Capture([pixels() for _ in range(6)],[0,40,80,120,160,200],declared=6)
    with VideoReader(capture(tmp_path,monkeypatch,fake),limit) as video:
        assert [f.index for f in video]==indices
        assert video.stop_reason==reason
    assert fake.released


def test_interior_bad_frame_and_early_decode_termination(tmp_path,monkeypatch):
    fake=Capture([pixels(),None,pixels()],[0,40,81],declared=8)
    with VideoReader(capture(tmp_path,monkeypatch,fake)) as video:
        assert [f.index for f in video]==[0,2]
        assert video.bad==1 and video.stop_reason=="early_decode_stop"
    assert fake.released


def test_cleanup_if_decoded_raster_exceeds_limit(tmp_path,monkeypatch):
    fake=Capture([np.zeros((82,100,3),np.uint8)],[0])
    with pytest.raises(ValueError,match="dimensions"):
        with VideoReader(capture(tmp_path,monkeypatch,fake),VideoLimits(max_edge=75)) as video:
            next(iter(video))
    assert fake.released


@pytest.mark.parametrize("config",[
    {"iou":0},{"max_age":float("nan")},{"minimum_hits":0},{"capacity":0},{"mode":"unknown"},
    {"low_score":.9},{"motion_sigma":-1},
])
def test_config_rejection(config):
    with pytest.raises(ValueError):
        TrackerConfig(**config)


def test_iou_broadcasting_and_empty_matching():
    assert iou_matrix([BOX],[(12,3,32,23)])[0,0]==pytest.approx(1/3)
    assert iou_matrix([], [BOX]).shape==(0,1)
    assert assign(iou_matrix([BOX],[]),.2)==([],[0],[])
    assert assign(iou_matrix([],[]),.2)==([],[],[])


def test_greedy_can_preclude_a_valid_hungarian_pair():
    scores=np.array([[.85,.77],[.78,.19]])
    assert assign(scores,.2,"greedy")==([(0,0)],[1],[1])
    assert assign(scores,.2)==([(0,1),(1,0)],[],[])
    assert assign(np.array([[.4,.4],[.4,.4]]),.4)==([(0,0),(1,1)],[],[])


def test_lifecycle_creation_confirmation_prediction_and_expiration():
    tracker=Tracker(TrackerConfig(mode="sort",max_age=.3))
    assert tracker.step(0,[Detection(BOX)])==[]
    assert tracker.tracks[0].lifecycle=="tentative"
    assert tracker.step(.04,None)==[]
    first=tracker.step(.08,[Detection(BOX)])
    assert first[0].observed and first[0].track_id==1
    predicted=tracker.step(.12,None)
    assert predicted[0].lifecycle=="confirmed" and not predicted[0].observed
    lost=tracker.step(.18,[])
    assert lost[0].lifecycle=="lost" and lost[0].uncertainty>first[0].uncertainty
    recovered=tracker.step(.24,[Detection(BOX)])
    assert recovered[0].track_id==1 and recovered[0].observed
    assert tracker.step(.62,[])==[] and tracker.removed==1
    assert tracker.step(.67,[Detection(BOX)])==[]
    assert tracker.step(.71,[Detection(BOX)])[0].track_id==2


def test_session_ids_restart_and_track_memory_is_bounded():
    settings=TrackerConfig(mode="hungarian",minimum_hits=1,max_age=.04,capacity=2)
    a,b=Tracker(settings),Tracker(settings)
    for i in range(300):
        values=a.step(i/10,[Detection(BOX)])
        assert len(a.tracks)==1 and values[0].track_id==i+1
    assert b.step(0,[Detection(BOX)])[0].track_id==1
    with pytest.raises(ValueError,match="capacity"):
        b.step(.2,[Detection(BOX)]*3)


def test_kalman_variable_time_long_missing_run_and_joseph_stability():
    motion=BoxMotion(BOX,65)
    baseline=motion.cov.copy()
    motion.predict(.06)
    assert motion.cov[0,0]>baseline[0,0]
    motion.update(MOVE)
    assert motion.mean[4]>0 and motion.box[0]>2
    predicted=motion.mean[0]
    motion.predict(.12)
    assert motion.mean[0]>predicted
    for i in range(400):
        motion.predict((.03,.062,.01)[i%3])
        if i%8==0:
            motion.update(MOVE)
    assert np.isfinite(motion.cov).all() and np.isfinite(motion.mean).all()
    assert np.linalg.eigvalsh(motion.cov).min()>=-1e-9


def test_crossing_without_appearance_retains_velocity_tracks_on_fixed_case():
    config=TrackerConfig(mode="sort",minimum_hits=1)
    store=Tracker(config)
    for i in range(15):
        a=(25+4*i,20,45+4*i,40)
        b=(95-4*i,22,115-4*i,42)
        expected_order=[a,b] if i%2==0 else [b,a]
        rows=store.step(i/25,[Detection(box) for box in expected_order])
    assert rows[0].track_id==1 and rows[0].box[0]>rows[1].box[0]


def test_two_stage_preserves_low_confidence_for_confirmed_tracks_only():
    tracker=Tracker(TrackerConfig(mode="two_stage",minimum_hits=1))
    assert tracker.step(0,[Detection(BOX,.4)])==[]
    assert tracker.step(.04,[Detection(BOX,.9)])[0].track_id==1
    found=tracker.step(.08,[Detection(MOVE,.4)])
    assert len(found)==1 and found[0].observed and found[0].track_id==1


def test_tracker_handles_empty_frames_and_rejects_duplicate_times():
    tracker=Tracker(TrackerConfig())
    assert tracker.step(0,None)==[]
    assert tracker.step(.04,[])==[]
    with pytest.raises(ValueError,match="increasing"):
        tracker.step(.04,[])


def test_metrics_known_switch_gap_and_false_positive():
    def emit(who,box=BOX):
        return TrackOutput(who,box,True,"confirmed",None)
    metrics=SequenceMetrics()
    metrics.frame({7:BOX},[emit(1)],None)
    metrics.frame({7:BOX},[],[])
    metrics.frame({7:BOX},[emit(2)],None)
    metrics.frame({7:BOX},[emit(2),emit(9,(50,50,80,80))],None)
    result=summary(metrics.totals(((7,1,2),)))
    assert result["switches"]==result["fragmentations"]==1
    assert result["false_positive_tracks"]==1
    assert result["idf1"]==.5 and result["mota"]==.25
    assert result["mean_matched_iou"]==1
    assert result["same_id_recoveries"]==0 and result["post_occlusion_matched"]==1
    assert result["hota"] is None


def test_offline_runner_skip_semantics_and_frame_memory(tmp_path,monkeypatch):
    seen=[]
    all_arrays=[]
    def images():
        for _ in range(30):
            frame=pixels()
            frame[3:23,2:22]=(20,220,25)
            all_arrays.append(ref(frame))
            yield frame
    fake=Capture(images(),list(range(0,1200,40)),declared=30)
    def observe(frame,detections,tracks,_event):
        assert sum(r() is not None for r in all_arrays)<=3
        seen.append((frame.index,detections is not None,tracks[0].observed))
    result=process_video(capture(tmp_path,monkeypatch,fake),GreenComponents(),interval=3,
                         config=TrackerConfig(mode="sort",minimum_hits=1),observer=observe)
    assert result["frames"]==30 and result["detector_calls"]==10
    assert seen[:4]==[(0,True,True),(1,False,False),(2,False,False),(3,True,True)]
    assert result["stop_reason"]=="eof" and result["peak_active"]==1 and fake.released


def test_jsonl_detector_skips_earlier_rows_and_preserves_scores(tmp_path):
    path=tmp_path/"detections.jsonl"
    path.write_text('{"frame_index":0,"detections":[]}\n'
                    '{"frame_index":2,"detections":[{"box":[0,0,10,10],"score":0.4}]}\n')
    with JsonlDetections(path) as detector:
        assert detector.detect(1)==[]
        assert detector.detect(2)==[Detection((0,0,10,10),.4)]


def test_real_mjpg_decode_and_annotated_output(tmp_path):
    input_path=tmp_path/"sample.avi"
    output_path=tmp_path/"annotated.avi"
    writer=cv2.VideoWriter(str(input_path),cv2.VideoWriter_fourcc(*"MJPG"),25,(72,64))
    assert writer.isOpened()
    try:
        for i in range(8):
            frame=pixels()
            frame[5:28,5+i:29+i]=(25,209,20)
            writer.write(frame)
    finally:
        writer.release()
    result=process_video(input_path,GreenComponents(),annotated_path=output_path,interval=2)
    assert result["frames"]==8 and result["source_fps"]==25
    with VideoReader(output_path) as reader:
        assert sum(1 for _ in reader)==8
    with pytest.raises(FileExistsError):
        process_video(input_path,GreenComponents(),annotated_path=output_path)


def test_video_import_has_no_image_api_or_face_model_dependency():
    check="import sys; import video_tracking.runner; assert 'face_engine' not in sys.modules; assert 'app' not in sys.modules"
    subprocess.run([sys.executable,"-c",check],check=True)
