"""One cooperative video worker, with bounded transfer to the owning Qt thread."""

from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from threading import Condition, Event
from time import perf_counter
import traceback

import cv2
from PyQt6.QtCore import QCoreApplication, QObject, QThread, Qt, pyqtSignal, pyqtSlot

from cezai.core.pipeline import FrameResult, VideoPipeline
from cezai.events.qt_bridge import QtViolationBridge


@dataclass(frozen=True)
class WorkerError:
    message: str
    exception_type: str
    details: str


class _StopRequested(Exception):
    """Cooperative cancellation while waiting for transfer buffer space."""


@contextmanager
def _closing_frames(frames):
    """Like closing(), but a close failure must not mask a processing error."""
    try:
        yield frames
    except BaseException as error:
        try:
            frames.close()
        except BaseException as cleanup_error:
            error.add_note(f"Pipeline close also failed: {cleanup_error!r}")
        raise
    else:
        frames.close()


class _TransferBuffer:
    """One preview, 64 events + one cancelled in-flight event, one wake-up."""

    def __init__(self, event_capacity: int = 64, *, preview_size=None) -> None:
        if preview_size is not None and (len(preview_size) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in preview_size)):
            raise ValueError("Preview bounds must be two positive integer dimensions.")
        self.preview_size = tuple(preview_size) if preview_size is not None else None
        self.condition = Condition()
        self.frame = None
        self.events = deque()
        self.event_capacity = event_capacity
        self.cancelled_event = None
        self.pending = False

    def _wake(self) -> bool:
        wake = not self.pending
        self.pending = True
        return wake

    def put_frame(self, result: FrameResult) -> bool:
        frame = result.frame
        height, width = frame.shape[:2]
        scale = min(1.0, self.preview_size[0] / width, self.preview_size[1] / height) if self.preview_size else 1.0
        # Opt-in radar payload only. Calibration retains the default full-resolution transfer.
        frame = (cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))),
                            interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy())
        frame.setflags(write=False)
        # Violations have a separate lossless channel; previews carry observations.
        snapshot = replace(result, frame=frame, violations=())
        with self.condition:
            self.frame = snapshot
            return self._wake()

    def put_event(self, event, stop: Event) -> bool:
        with self.condition:
            while len(self.events) >= self.event_capacity:
                if stop.is_set():
                    # Preserve the in-flight notification without blocking shutdown.
                    self.cancelled_event = event
                    raise _StopRequested()
                self.condition.wait(.05)
            self.events.append(event)
            return self._wake()

    def take(self):
        with self.condition:
            frame, events = self.frame, tuple(self.events)
            if self.cancelled_event is not None:
                events += (self.cancelled_event,)
                self.cancelled_event = None
            self.frame = None
            self.events.clear()
            self.pending = False
            self.condition.notify_all()
            return frame, events


class VideoWorker(QObject):
    """Created without heavy resources; run() constructs the pipeline in QThread."""

    started = pyqtSignal()
    data_ready = pyqtSignal()
    error = pyqtSignal(object)
    finished = pyqtSignal(str)  # completed | stopped | error

    def __init__(self, pipeline_factory: Callable[[], VideoPipeline],
                 transfer: _TransferBuffer, stop: Event) -> None:
        super().__init__()
        self._pipeline_factory = pipeline_factory
        self._transfer, self._stop = transfer, stop
        self.outcome = "error"
        self.failure = None

    def _should_stop(self) -> bool:
        return self._stop.is_set() or QThread.currentThread().isInterruptionRequested()

    @pyqtSlot(object)
    def _on_violation(self, event) -> None:
        if self._transfer.put_event(event, self._stop):
            self.data_ready.emit()

    @pyqtSlot()
    def run(self) -> None:
        bridge, pipeline = None, None
        primary_error = None
        try:
            if self._should_stop():
                self.outcome = "stopped"
                return
            self.started.emit()
            pipeline = self._pipeline_factory()
            bridge = QtViolationBridge(self)
            bridge.violation_detected.connect(self._on_violation, Qt.ConnectionType.DirectConnection)
            pipeline.subject.attach(bridge)
            analysis_started = perf_counter()
            processed_frames = 0
            # closing also handles errors in frame transfer and early cancellation.
            with _closing_frames(pipeline.run(should_stop=self._should_stop)) as frames:
                for result in frames:
                    processed_frames += 1
                    if result.processed_frames == 0:
                        # Demo/custom sources have no native timing; count actual yields,
                        # independently of previews dropped by the bounded transfer buffer.
                        result = replace(result, processed_frames=processed_frames,
                                         analysis_seconds=perf_counter() - analysis_started)
                    if self._transfer.put_frame(result):
                        self.data_ready.emit()
                    if self._should_stop():
                        break
            self.outcome = "stopped" if self._should_stop() else "completed"
        except _StopRequested as stopped:
            if getattr(stopped, "__notes__", ()):
                primary_error = stopped
                self.outcome = "error"
            else:
                self.outcome = "stopped"
        except BaseException as error:
            primary_error = error
            self.outcome = "error"
        finally:
            # FIX-PLATE-10: also release a prepared OCR worker if bridge setup fails.
            close_prepared = getattr(pipeline, 'close', None)
            if close_prepared is not None:
                try:
                    close_prepared()
                except BaseException as cleanup_error:
                    if primary_error is not None:
                        primary_error.add_note(f'Prepared analysis close also failed: {cleanup_error!r}')
                    else:
                        primary_error = cleanup_error
                        self.outcome = 'error'
            if bridge is not None and pipeline is not None:
                try:
                    pipeline.subject.detach(bridge)
                except BaseException as cleanup_error:
                    if primary_error is not None:
                        primary_error.add_note(f"Qt observer detach also failed: {cleanup_error!r}")
                    else:
                        primary_error = cleanup_error
                        self.outcome = "error"
                bridge.deleteLater()
            if primary_error is not None:
                self.failure = WorkerError(
                    f"Video işleme başarısız: {primary_error}",
                    type(primary_error).__name__,
                    "".join(traceback.format_exception(primary_error)),
                )
                self.error.emit(self.failure)
            self.finished.emit(self.outcome)


class VideoSession(QObject):
    """Owner-thread controller. Keep alive until finished, or call shutdown().

    No parent is accepted: destruction of a UI parent must not delete a running
    QThread. Active sessions keep strong references, and app shutdown joins them.
    Only one session may run at a time, including across controller instances.
    Connect GUI receivers in this object's thread. A slow GUI drops previews,
    not events; a full event buffer backpressures the worker cooperatively.
    """

    started = pyqtSignal()
    frame_ready = pyqtSignal(object)  # detached FrameResult, violations=()
    violation_detected = pyqtSignal(object)  # notification, not DB success
    error = pyqtSignal(object)  # immutable WorkerError
    finished = pyqtSignal(str)
    _active_sessions: set = set()

    def __init__(self) -> None:
        super().__init__()
        self._thread = None
        self._worker = None
        self._transfer = None
        self._stop = Event()
        self._generation = 0
        app = QCoreApplication.instance()
        if app is None:
            raise RuntimeError("Create QCoreApplication/QApplication before VideoSession.")
        if QThread.currentThread() != app.thread():
            raise RuntimeError("Create VideoSession in the application's main Qt thread.")
        app.aboutToQuit.connect(self.shutdown)

    def _check_owner(self) -> None:
        if QThread.currentThread() != self.thread():
            raise RuntimeError("VideoSession methods must run in their owning Qt thread.")

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    @classmethod
    def has_active_session(cls) -> bool:
        """Public integration guard for settings changes during processing."""
        # Management code must not depend on the private session registry.
        return bool(cls._active_sessions)

    def start(self, pipeline_factory: Callable[[], VideoPipeline], *, preview_size=None) -> None:
        from cezai.ui import activity
        with activity.lock:
            if activity.maintenance:
                raise RuntimeError('Arşiv temizliği sırasında analiz başlatılamaz.')
            self._start_unlocked(pipeline_factory, preview_size=preview_size)

    def _start_unlocked(self, pipeline_factory, *, preview_size=None):
        self._check_owner()
        if self._active_sessions:
            raise RuntimeError("A video session is already active.")
        if not callable(pipeline_factory):
            raise TypeError("pipeline_factory must be callable, not an existing pipeline.")
        self._stop = Event()
        self._generation += 1
        generation = self._generation
        self._transfer = _TransferBuffer(preview_size=preview_size)
        thread = QThread()
        worker = VideoWorker(pipeline_factory, self._transfer, self._stop)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.started.connect(partial(self._started, generation), Qt.ConnectionType.QueuedConnection)
        worker.data_ready.connect(partial(self._drain, generation), Qt.ConnectionType.QueuedConnection)
        # quit() is thread-safe; direct delivery avoids waiting on a blocked GUI.
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(partial(self._thread_finished, generation), Qt.ConnectionType.QueuedConnection)
        self._thread, self._worker = thread, worker
        self._active_sessions.add(self)
        thread.start()

    @pyqtSlot()
    def stop(self) -> None:
        self._check_owner()
        self._stop.set()  # Works even before QThread has started its event loop.
        if self._thread is not None:
            self._thread.requestInterruption()

    @pyqtSlot(int)
    def _started(self, generation: int) -> None:
        if generation != self._generation or self._thread is None:
            return  # sender() can be None after a fast worker is deleted.
        self.started.emit()

    @pyqtSlot(int)
    def _drain(self, generation: int) -> None:
        if generation != self._generation:
            return
        if self._transfer is None:
            return
        frame, events = self._transfer.take()
        for event in events:
            self.violation_detected.emit(event)
        if frame is not None:
            self.frame_ready.emit(frame)

    @pyqtSlot(int)
    def _thread_finished(self, generation: int) -> None:
        if generation != self._generation:
            return
        # A queued old completion must never join a newly running thread.
        if self._thread is None or not self._thread.isFinished():
            return
        self._thread.wait()
        outcome = self._worker.outcome
        failure = self._worker.failure
        self._drain(generation)
        thread = self._thread
        self._thread = self._worker = self._transfer = None
        self._active_sessions.discard(self)
        thread.deleteLater()
        if failure is not None:
            self.error.emit(failure)
        self.finished.emit(outcome)

    @pyqtSlot()
    def shutdown(self) -> None:
        """Stop and join for application exit; waits for any native model call."""
        self._check_owner()
        self.stop()
        if self._thread is not None:
            self._thread.wait()
            self._thread_finished(self._generation)

    @pyqtSlot()
    def deleteLater(self) -> None:
        self._check_owner()
        if self.is_running:
            raise RuntimeError("Stop/join the video session before deleting it.")
        super().deleteLater()
