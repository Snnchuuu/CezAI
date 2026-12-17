"""Package 1: original-pixel evidence, opt-in preview payload and independent rates."""
from threading import Event

import numpy as np
import pytest

from cezai.core.pipeline import FrameResult, _marked_evidence
from cezai.vision.tracker import TrackedVehicle
from cezai.vision.homography import ViewTransformer
from cezai.vision.plate_reader import PlateReader, PlateResult, UNREADABLE
from cezai.ui.workers import VideoSession, _TransferBuffer
from cezai.ui.radar_view import RadarView
from test_pipeline import session
from test_workers import FakePipeline, wait_for


def vehicle(tid, kind, box):
    return TrackedVehicle(tid, box, .9, 2, kind)


def test_two_violations_mark_only_their_own_track_and_preserve_input():
    tracks = [vehicle(1, "car", (50, 100, 120, 180)), vehicle(2, "bus", (400, 300, 500, 400))]
    view = ViewTransformer([(0, 0), (639, 0), (639, 479), (0, 479)], 639, 479)
    saved = []
    pipeline, reader, *_ = session([tracks], view_transformer=view,
        evidence_writer=lambda event, *_: saved.append(event.evidence_frame.copy()) or "new.jpg")
    reader.frames = [np.zeros((480, 640, 3), np.uint8)]
    original = reader.frames[0].copy()
    result = list(pipeline.run())[0]
    a, b = result.violations
    assert len(saved) == 2
    assert np.array_equal(reader.frames[0], original)
    assert np.array_equal(result.frame, original)
    assert a.evidence_frame.shape == b.evidence_frame.shape == original.shape
    assert tuple(a.evidence_frame[100, 50]) == (0, 0, 255)
    assert not a.evidence_frame[300, 400].any()
    assert tuple(b.evidence_frame[300, 400]) == (0, 0, 255)
    assert not b.evidence_frame[100, 50].any()
    assert np.array_equal(saved[0], a.evidence_frame)
    assert not np.shares_memory(a.evidence_frame, b.evidence_frame)
    assert not np.shares_memory(a.evidence_frame, reader.frames[0])
    a.evidence_frame[:] = 123
    assert np.array_equal(saved[1], b.evidence_frame)
    assert np.array_equal(reader.frames[0], original)


def test_turkish_class_speed_and_limit_are_rendered(monkeypatch):
    from PIL import ImageDraw
    texts = []
    original = ImageDraw.ImageDraw.text
    def draw(self, xy, text, *args, **kwargs):
        texts.append(text)
        return original(self, xy, text, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", draw)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    result = _marked_evidence(frame, vehicle(22, "bus", (300, 300, 600, 700)), 118.38, 90)
    assert any("22" in text and "Otobüs" in text for text in texts)
    assert any("Hız: 118,38 km/sa" in text and "Limit: 90 km/sa" in text for text in texts)
    assert result.shape == frame.shape and not frame.any()


@pytest.mark.parametrize("shape,expected", [((2160,3840,3),(1080,1920,3)),
    ((3840,2160,3),(1080,607,3)), ((720,1280,3),(720,1280,3)), ((2160,2160,3),(1080,1080,3))])
def test_radar_preview_bounds_aspect_no_upscale_and_owned_storage(shape,expected):
    source = np.zeros(shape,np.uint8)
    result = FrameResult(10, .4, source, (), (),25,11,1.1)
    buffer = _TransferBuffer(preview_size=(1920,1080))
    assert buffer.put_frame(result)
    preview, _ = buffer.take()
    assert preview.frame.shape == expected
    assert not np.shares_memory(source, preview.frame) and not preview.frame.flags.writeable
    assert abs(preview.frame.shape[1]/preview.frame.shape[0] - shape[1]/shape[0]) < .002
    assert (preview.source_fps,preview.processed_frames,preview.analysis_seconds)==(25,11,1.1)
    assert source.shape == shape


def test_default_calibration_transfer_keeps_original_dimensions():
    frame=np.zeros((1200,2200,3),np.uint8)
    buffer=_TransferBuffer()
    buffer.put_frame(FrameResult(0,0,frame,(),()))
    result,_=buffer.take()
    assert result.frame.shape==frame.shape


def test_real_worker_preview_is_small_but_event_evidence_is_full_resolution():
    controller=VideoSession()
    pipeline=FakePipeline(count=1)
    pipeline.frame=np.zeros((2160,3840,3),np.uint8)
    frames,events,done,errors=[],[],[],[]
    controller.frame_ready.connect(frames.append)
    controller.violation_detected.connect(events.append)
    controller.finished.connect(done.append)
    controller.error.connect(errors.append)
    try:
        controller.start(lambda:pipeline,preview_size=(1920,1080))
        wait_for(lambda:bool(done))
        assert not errors and done==["completed"]
        assert frames[0].frame.shape==(1080,1920,3)
        assert frames[0].processed_frames == 1 and frames[0].analysis_seconds > 0
        assert events[0].evidence_frame.shape==(2160,3840,3)
        assert pipeline.closed.is_set() and not controller.is_running
    finally:
        controller.shutdown()


def test_analysis_fps_counts_processed_frames_and_excludes_model_loading(monkeypatch):
    import cezai.core.pipeline as module
    now=[0.]
    monkeypatch.setattr(module,"perf_counter",lambda:now[0])
    pipeline,reader,tracker,*_=session([[vehicle(1,"car",(1,1,5,5))]]*2)
    def load():
        now[0]+=100  # Simulated heavy model setup; not analysis time.
        return tracker
    def frames():
        for i in (100,104):
            now[0]+=.2
            yield i,reader.frames[0]
    pipeline.tracker_factory=load
    reader.read_frames=frames
    results=list(pipeline.run())
    assert [r.processed_frames for r in results]==[1,2]
    assert [r.frame_idx for r in results]==[100,104]
    assert results[-1].analysis_seconds==pytest.approx(.4)
    assert results[-1].processed_frames/results[-1].analysis_seconds==pytest.approx(5)
    assert results[-1].source_fps==10


def test_source_analysis_preview_rates_are_distinct_and_label_is_throttled(monkeypatch):
    import cezai.ui.radar_view as module
    now=[100.]
    monkeypatch.setattr(module,"perf_counter",lambda:now[0])
    view=RadarView()
    frame=np.zeros((20,30,3),np.uint8)
    try:
        view.show_frame(FrameResult(500,20,frame,(),(),25,100,10))
        first=view.previewMeta.text()
        assert "Kaynak video FPS: 25,00" in first and "Analiz FPS: 10,00" in first
        now[0]=100.2
        view.show_frame(FrameResult(550,22,frame,(),(),25,200,20))
        assert view.previewMeta.text().split(" · Kare")[0] == first.split(" · Kare")[0]
        assert "Kare 550 · 22,0 sn" in view.previewMeta.text()
        now[0]=100.6
        view.show_frame(FrameResult(700,28,frame,(),(),25,300,30))
        assert "Önizleme FPS: 3,33" in view.previewMeta.text()
        now[0]=100.7
        view.show_frame(FrameResult(800,32,frame,(),(),25,400,100))
        view.finish_metrics()
        assert "Analiz FPS: 4,00" in view.previewMeta.text()
        view.reset()
        assert view._preview_count==0 and view._last_result is None
    finally:
        view.close()


def ocr_schedule(*,gate,entry,valid_outside):
    # Exercise the unchanged real PlateReader scheduling on controlled crops.
    reader=object.__new__(PlateReader)
    reader.read_every_n_frames=5;reader.max_reads_per_track=8;reader.min_votes=2
    reader._votes={};reader._attempts={};reader._last_frame={}
    calls=[]
    def read(frame,bbox):
        idx=int(frame[0,0,0]);calls.append(idx)
        valid=valid_outside if idx<entry else not valid_outside
        return PlateResult("06 ABC 123" if valid else UNREADABLE,valid,.99 if valid else 0)
    reader.read=read
    confirmed_at_entry=False
    for idx in range(entry+11):
        if not gate or idx>=entry:
            reader.update(1,np.full((2,2,3),idx,np.uint8),(0,0,2,2),idx)
        if idx==entry:confirmed_at_entry=reader.is_confirmed(1)
    return calls,confirmed_at_entry,reader.is_confirmed(1)


def test_roi_gate_can_lose_a_plate_confirmed_before_entry():
    baseline=ocr_schedule(gate=False,entry=10,valid_outside=True)
    gated=ocr_schedule(gate=True,entry=10,valid_outside=True)
    assert baseline[0]==[0,5] and baseline[1] and baseline[2]
    assert gated[0]==[10,15,20] and not gated[1] and not gated[2]


def test_roi_gate_can_preserve_attempts_but_does_not_prove_no_accuracy_loss():
    baseline=ocr_schedule(gate=False,entry=40,valid_outside=False)
    gated=ocr_schedule(gate=True,entry=40,valid_outside=False)
    assert baseline[0]==list(range(0,40,5)) and not baseline[2]
    assert gated[0]==[40,45] and gated[2]


def test_pipeline_keeps_pre_entry_reading_advantage_until_safe_gate_is_proven():
    pipeline,_,_,plates,_=session([[vehicle(1,"car",(2,100,5,101))],
                                  [vehicle(1,"car",(2,20,5,21))]])
    result=list(pipeline.run())
    assert plates.update.call_count==2
    assert not result[0].vehicles[0].measurement.penalty_eligible
    assert result[1].vehicles[0].measurement.penalty_eligible


def test_radar_session_opts_in_without_resizing_calibration_session(monkeypatch):
    from cezai.ui.main_window import MainWindow
    from cezai.ui.auth import UserIdentity
    window = MainWindow(identity=UserIdentity(1, "test_view", "admin"), analysis_factory=lambda path: FakePipeline())
    window._video_path = "test.mp4"
    window.calibration_data = object()
    calls=[]
    monkeypatch.setattr(window.session,"start",lambda factory,**kw:calls.append(kw))
    try:
        window.start_processing()
        assert calls==[{"preview_size":(1920,1080)}]
        assert window.preview_session._transfer is None
    finally:
        window.close()


def test_opt_in_preview_shutdown_joins_without_gui_drain():
    controller = VideoSession()
    pipeline = FakePipeline(count=50, block=Event())
    pipeline.frame = np.zeros((2160, 3840, 3), np.uint8)
    controller.start(lambda: pipeline, preview_size=(1920, 1080))
    wait_for(pipeline.entered.is_set)
    controller.shutdown()
    assert not controller.is_running and pipeline.closed.is_set()


def test_logout_stops_opt_in_radar_worker_before_closing():
    from cezai.ui.main_window import MainWindow
    from cezai.ui.auth import UserIdentity
    pipeline = FakePipeline(count=50, block=Event())
    pipeline.frame = np.zeros((2160, 3840, 3), np.uint8)
    window = MainWindow(identity=UserIdentity(1, "test_view", "admin"),
                        analysis_factory=lambda path: pipeline)
    window._video_path = "test.mp4"
    window.calibration_data = object()
    window.show()
    try:
        window.start_processing()
        wait_for(pipeline.entered.is_set)
        assert window.session._transfer.preview_size == (1920, 1080)
        window.logout()
        wait_for(lambda: not window.session.is_running)
        wait_for(lambda: not window.isVisible())
        assert pipeline.closed.is_set() and window._identity is None
    finally:
        window.session.shutdown()
        window.close()


def test_coalesced_preview_still_reports_all_processed_frames():
    controller = VideoSession()
    pipeline = FakePipeline(count=30)
    frames, done = [], []
    controller.frame_ready.connect(frames.append)
    controller.finished.connect(done.append)
    try:
        controller.start(lambda: pipeline, preview_size=(1920, 1080))
        # Deliberately do not drain the GUI; the worker must finish independently.
        assert pipeline.closed.wait(3)
        wait_for(lambda: bool(done))
        assert len(frames) < 30 and frames[-1].processed_frames == 30
        assert frames[-1].frame_idx == 29
    finally:
        controller.shutdown()


def test_calibration_main_window_receives_original_4k_pixels(tmp_path):
    from cezai.ui.main_window import MainWindow
    from cezai.ui.auth import UserIdentity
    from cezai.ui.calibration_view import FirstFramePipeline
    path = tmp_path / "preview.mp4"
    path.touch()
    frame = np.zeros((2160, 3840, 3), np.uint8)
    released = []
    class Reader:
        def __init__(self, path):
            pass
        def get_frame(self, index):
            assert index == 0
            return frame
        def release(self):
            released.append(True)
    window = MainWindow(identity=UserIdentity(1, "test_view", "admin"),
        preview_pipeline_factory=lambda path: FirstFramePipeline(path, reader_factory=Reader))
    try:
        window._video_path = str(path)
        window.calibration_view.set_video(str(path))
        window._load_calibration_frame()
        wait_for(lambda: not window.preview_session.is_running)
        image = window.calibration_view.canvas.image
        assert (image.width(), image.height()) == (3840, 2160)
        assert released == [True]
    finally:
        window.preview_session.shutdown()
        window.close()
