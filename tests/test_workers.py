from threading import Event, get_ident
import time

import numpy as np
import pytest
from PyQt6.QtCore import QCoreApplication, QObject, QThread, pyqtSlot
from PyQt6.QtTest import QTest

from cezai.core.observers import ViolationEvent, ViolationSubject
from cezai.core.pipeline import FrameResult, SpeedMeasurement, VehicleObservation
from cezai.ui.workers import VideoSession, _TransferBuffer, _closing_frames


@pytest.fixture(scope="module")
def app():
    instance = QCoreApplication.instance() or QCoreApplication([])
    yield instance


def wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("Timed out waiting for Qt worker")
        QTest.qWait(5)


@pytest.fixture
def session(app):
    controller = VideoSession()
    yield controller
    controller.shutdown()
    QCoreApplication.processEvents()


class FakePipeline:
    def __init__(self, *, count=3, failure=None, block=None):
        self.subject = ViolationSubject()
        self.count, self.failure, self.block = count, failure, block
        self.closed = Event()
        self.entered = Event()
        self.thread_id = None
        self.frame = np.zeros((2, 2, 3), dtype=np.uint8)

    def run(self, *, should_stop):
        self.thread_id = get_ident()
        self.entered.set()
        try:
            if self.block is not None:
                while not self.block.is_set() and not should_stop():
                    time.sleep(.001)
            for index in range(self.count):
                if should_stop():
                    return
                if self.failure is not None:
                    raise self.failure
                event = ViolationEvent(index, "car", 130, 100, 3135,
                                       evidence_frame=self.frame)
                self.subject.notify(event)
                observation = VehicleObservation(index, "car", None, 100,
                                                 SpeedMeasurement(130, True, True, "measured"))
                yield FrameResult(index, index / 10, self.frame, (observation,), (event,))
                self.frame[:] = 99
        finally:
            self.closed.set()


def test_pipeline_construction_and_processing_run_in_worker_thread(session):
    factory_thread = []
    pipelines = []
    def factory():
        factory_thread.append(get_ident())
        pipeline = FakePipeline()
        pipelines.append(pipeline)
        return pipeline
    finished, frames, events, errors, starts = [], [], [], [], []
    session.started.connect(lambda: starts.append(get_ident()))
    session.finished.connect(finished.append)
    session.frame_ready.connect(frames.append)
    session.violation_detected.connect(events.append)
    session.error.connect(errors.append)
    main = get_ident()
    session.start(factory)
    wait_for(lambda: bool(finished))
    assert factory_thread[0] != main
    assert pipelines[0].thread_id == factory_thread[0]
    assert starts == [main]
    assert finished == ["completed"]
    assert not errors
    assert len(events) == 3
    assert frames and frames[-1].frame_idx == 2
    assert not frames[-1].frame.flags.writeable
    assert not np.shares_memory(frames[-1].frame, pipelines[0].frame)
    assert not events[0].evidence_frame.any()
    assert pipelines[0].closed.is_set()
    assert not pipelines[0].subject.observers  # bridge detached
    assert not session.is_running


def test_signal_slots_execute_in_owning_thread(session):
    class Receiver(QObject):
        def __init__(self):
            super().__init__()
            self.threads = []
        @pyqtSlot(object)
        def frame(self, result):
            self.threads.append(QThread.currentThread())
    receiver = Receiver()
    done = []
    session.frame_ready.connect(receiver.frame)
    session.finished.connect(done.append)
    session.start(lambda: FakePipeline())
    wait_for(lambda: bool(done))
    assert receiver.threads
    assert all(thread == QCoreApplication.instance().thread() for thread in receiver.threads)


def test_stop_works_while_worker_event_loop_is_busy(session):
    pipeline = FakePipeline(count=100, block=Event())
    done, errors = [], []
    session.finished.connect(done.append)
    session.error.connect(errors.append)
    session.start(lambda: pipeline)
    wait_for(pipeline.entered.is_set)
    session.stop()
    wait_for(lambda: bool(done))
    assert done == ["stopped"]
    assert not errors
    assert pipeline.closed.is_set()


def test_immediate_stop_before_worker_start(session):
    constructed, done = [], []
    def factory():
        constructed.append(True)
        return FakePipeline()
    session.finished.connect(done.append)
    session.start(factory)
    session.stop()
    wait_for(lambda: bool(done))
    assert done == ["stopped"]


@pytest.mark.parametrize("during_factory", [False, True])
def test_errors_are_distinct_from_stop_and_sent_before_finished(session, during_factory):
    pipeline = FakePipeline(failure=RuntimeError("DB write failed"))
    order, errors = [], []
    def factory():
        if during_factory:
            raise ValueError("model load failed")
        return pipeline
    session.error.connect(lambda error: (errors.append(error), order.append("error")))
    session.finished.connect(lambda state: order.append(state))
    session.start(factory)
    wait_for(lambda: not session.is_running)
    assert order == ["error", "error"]  # error signal then finished('error')
    assert len(errors) == 1
    assert "Video işleme başarısız" in errors[0].message
    assert errors[0].exception_type == ("ValueError" if during_factory else "RuntimeError")
    assert "Traceback" in errors[0].details
    if not during_factory:
        assert pipeline.closed.is_set()


def test_observer_failure_is_not_reported_as_database_success(session):
    class Broken:
        def on_violation(self, event):
            raise RuntimeError("commit failed")
    pipeline = FakePipeline()
    pipeline.subject.attach(Broken())  # before bridge
    events, errors, done = [], [], []
    session.violation_detected.connect(events.append)
    session.error.connect(errors.append)
    session.finished.connect(done.append)
    session.start(lambda: pipeline)
    wait_for(lambda: bool(done))
    assert done == ["error"]
    assert len(errors) == 1 and not events
    assert pipeline.closed.is_set()


def test_one_active_session_across_controllers_and_no_deletion_while_running(session):
    pipeline = FakePipeline(block=Event())
    other = VideoSession()
    session.start(lambda: pipeline)
    try:
        with pytest.raises(RuntimeError, match="already active"):
            session.start(lambda: FakePipeline())
        with pytest.raises(RuntimeError, match="already active"):
            other.start(lambda: FakePipeline())
        with pytest.raises(RuntimeError, match="before deleting"):
            session.deleteLater()
    finally:
        session.shutdown()
        other.shutdown()


def test_sequential_sessions_can_restart_after_join(session):
    done = []
    session.finished.connect(done.append)
    session.start(lambda: FakePipeline(count=1))
    wait_for(lambda: len(done) == 1)
    session.start(lambda: FakePipeline(count=1))
    wait_for(lambda: len(done) == 2)
    assert done == ["completed", "completed"]


def test_slow_gui_coalesces_frames_and_bounds_violation_queue(session):
    pipeline = FakePipeline(count=1000)
    done, frames, events = [], [], []
    session.finished.connect(done.append)
    session.frame_ready.connect(frames.append)
    session.violation_detected.connect(events.append)
    session.start(lambda: pipeline)
    # Intentionally do not process GUI events while producer fills its buffer.
    assert pipeline.entered.wait(2)
    time.sleep(.05)
    transfer = session._transfer
    with transfer.condition:
        assert len(transfer.events) <= transfer.event_capacity == 64
        assert transfer.pending
    session.stop()
    wait_for(lambda: bool(done))
    assert done == ["stopped"]
    assert pipeline.closed.is_set()
    assert len(frames) < 1000
    # Cancellation also delivers the one notification that was waiting for space.
    assert [event.track_id for event in events] == list(range(len(events)))


def test_normal_backpressure_preserves_all_events(session):
    pipeline = FakePipeline(count=150)
    done, events = [], []
    session.finished.connect(done.append)
    session.violation_detected.connect(events.append)
    session.start(lambda: pipeline)
    wait_for(lambda: bool(done))
    assert done == ["completed"]
    assert [event.track_id for event in events] == list(range(150))


def test_preview_buffer_has_one_detached_latest_frame():
    buffer = _TransferBuffer()
    array = np.zeros((2, 2, 3), np.uint8)
    assert buffer.put_frame(FrameResult(1, .1, array, (), ()))
    assert not buffer.put_frame(FrameResult(2, .2, array, (), ()))
    array[:] = 99
    frame, events = buffer.take()
    assert frame.frame_idx == 2 and not frame.frame.any()
    assert frame.violations == () and events == ()
    assert not buffer.pending


def test_cleanup_does_not_mask_processing_error():
    class Frames:
        def close(self):
            raise OSError("cleanup failed")
    failure = RuntimeError("processing failed")
    with pytest.raises(RuntimeError) as caught:
        with _closing_frames(Frames()):
            raise failure
    assert caught.value is failure
    assert "cleanup failed" in failure.__notes__[0]


def test_shutdown_joins_even_without_gui_processing(session):
    pipeline = FakePipeline(block=Event())
    done = []
    session.finished.connect(done.append)
    session.start(lambda: pipeline)
    assert pipeline.entered.wait(2)
    session.shutdown()
    assert not session.is_running
    assert done == ["stopped"]
    assert pipeline.closed.is_set()


def test_shutdown_then_immediate_restart_ignores_old_queued_completion(session):
    first = FakePipeline(block=Event())
    session.start(lambda: first)
    assert first.entered.wait(2)
    session.shutdown()  # GUI has not yet processed first thread's finish signal.
    second = FakePipeline(block=Event())
    session.start(lambda: second)
    assert second.entered.wait(2)
    QCoreApplication.processEvents()
    assert session.is_running
    session.stop()
    wait_for(lambda: not session.is_running)
    assert first.closed.is_set() and second.closed.is_set()
