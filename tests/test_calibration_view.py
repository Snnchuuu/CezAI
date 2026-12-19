from threading import Event, get_ident
import time

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QCoreApplication, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog

from cezai.ui.auth import UserIdentity
from cezai.ui.calibration import image_rect
from cezai.ui.calibration_view import CalibrationView, FirstFramePipeline
from cezai.ui.main_window import MainWindow


def wait_for(predicate):
    end = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > end:
            pytest.fail("calibration preview did not finish")
        QTest.qWait(5)


@pytest.fixture
def view():
    widget = CalibrationView(lambda: True)
    widget.resize(900, 700)
    widget.set_video("synthetic.mp4")
    widget.set_frame("synthetic.mp4", np.zeros((100, 200, 3), np.uint8))
    widget.show()
    QCoreApplication.processEvents()
    yield widget
    widget.close()


def points(view):
    for point in ((10, 10), (180, 10), (180, 90), (10, 90)):
        view.add_point(*point)


def test_canvas_click_mapping_outside_and_resize(view):
    canvas = view.canvas
    left, top, width, height = image_rect(canvas.width(), canvas.height(), 200, 100)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(round(left + width / 2), round(top + height / 2)))
    original = canvas.points
    assert original[0][0] == pytest.approx(100, abs=.3)
    assert original[0][1] == pytest.approx(50, abs=.3)
    if top > 2:
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(10, 1))
        assert canvas.points == original
    elif left > 2:
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(1, canvas.height() // 2))
        assert canvas.points == original
    view.resize(1200, 850)
    QCoreApplication.processEvents()
    assert canvas.points == original
    assert "2. noktayı seçin: üst/uzak sağ" == view.pointInstruction.text()


def test_explicit_measures_apply_undo_clear_and_invalidation(view):
    assert view.widthInput.value() == view.lengthInput.value() == 0
    assert not view.applyButton.isEnabled()
    points(view)
    assert not view.applyButton.isEnabled()
    view.widthInput.setValue(8)
    view.lengthInput.setValue(40)
    assert view.applyButton.isEnabled()
    view.applyButton.click()
    assert view.data is not None
    assert "Kalibrasyon uygulandı" in view.calibrationStatus.text()
    view.lengthInput.setValue(50)
    assert view.data is None
    view.apply()
    view.undoButton.click()
    assert len(view.canvas.points) == 3 and view.data is None
    view.clearButton.click()
    assert not view.canvas.points


def test_duplicate_invalid_quad_and_video_change(view):
    view.add_point(10, 10)
    view.add_point(10, 10)
    assert len(view.canvas.points) == 1
    view.clear_points()
    for point in ((10, 10), (180, 90), (180, 10), (10, 90)):
        view.add_point(*point)
    view.widthInput.setValue(8)
    view.lengthInput.setValue(40)
    view.apply()
    assert view.data is None
    assert "geçersiz" in view.calibrationStatus.text()
    view.set_video("other.mp4")
    assert not view.has_frame and not view.canvas.points
    assert view.widthInput.value() == view.lengthInput.value() == 0
    view.set_frame("synthetic.mp4", np.zeros((10, 10, 3), np.uint8))
    assert not view.has_frame  # stale asynchronous result ignored


def test_locked_and_unauthorized_operations_do_not_change_calibration(view):
    points(view)
    view.widthInput.setValue(8)
    view.lengthInput.setValue(40)
    view.apply()
    saved = view.data
    view.set_locked(True)
    view.undo()
    view.clear_points()
    view.widthInput.setValue(99)
    view.set_video("must_not_replace.mp4")
    view.apply()
    assert view.data is saved
    assert view.video_path.endswith("synthetic.mp4")
    assert view.widthInput.value() == 8
    view.set_locked(False)
    view._permission_check = lambda: False
    view.clear_points()
    view.apply()
    assert view.data is saved


@pytest.mark.parametrize("role", ["operator", "admin"])
def test_selected_video_preview_uses_worker_and_invalidates_on_change(role, tmp_path, monkeypatch):
    constructed, released, requested_paths = [], [], []
    class Reader:
        def get_frame(self, index):
            return np.zeros((100, 200, 3), np.uint8)
        def release(self):
            released.append(True)
    def preview_factory(path):
        requested_paths.append(path)
        constructed.append(get_ident())
        return FirstFramePipeline(path, lambda path: Reader())
    window = MainWindow(identity=UserIdentity(1, "user", role), preview_pipeline_factory=preview_factory)
    path = tmp_path / "selected.mp4"
    path.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    main_thread = get_ident()
    try:
        if role == 'operator':
            window.select_video()
            window.calibrationNav.click()
            assert requested_paths == [] and not window.preview_session.is_running
            assert not window.authorize_action('calibration')
            return
        window.select_video()
        window.calibrationNav.click()
        wait_for(lambda: not window.preview_session.is_running)
        assert requested_paths == [str(path)]
        assert constructed[0] != main_thread
        assert released == [True]
        view = window.calibration_view
        assert window.pages.currentWidget() is view and view.has_frame
        points(view)
        view.widthInput.setValue(8)
        view.lengthInput.setValue(40)
        view.apply()
        assert window.calibration_data is not None
        assert not window.radar.startButton.isEnabled()  # calibration alone isn't DB integration
        other = tmp_path / "other.mp4"
        other.touch()
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(other), ""))
        window.select_video()
        assert window.calibration_data is None and not view.has_frame
    finally:
        window.close()
        wait_for(lambda: not window.preview_session.is_running)
        window.close()


def test_preview_blocks_video_mutation_and_logout_waits_for_release(tmp_path, monkeypatch):
    entered, release, closed = Event(), Event(), Event()
    class Reader:
        def get_frame(self, index):
            entered.set()
            while not release.is_set():
                time.sleep(.001)
            return np.zeros((10, 20, 3), np.uint8)
        def release(self):
            closed.set()
    window = MainWindow(identity=UserIdentity(1, "admin", "admin"),
                        preview_pipeline_factory=lambda path: FirstFramePipeline(path, lambda path: Reader()))
    path = tmp_path / "selected.mp4"
    path.touch()
    calls = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (calls.append(True) or str(path), ""))
    window.select_video()
    window.calibrationNav.click()
    logged_out = []
    window.logout_requested.connect(lambda: logged_out.append(True))
    try:
        wait_for(entered.is_set)
        window.select_video()
        assert calls == [True]
        assert not window.radar.startButton.isEnabled()
        window.logout()
        assert not logged_out
    finally:
        release.set()
    wait_for(lambda: bool(logged_out))
    assert closed.is_set() and not window.preview_session.is_running
    assert window.calibration_data is None
    window.close()


def test_unknown_role_cannot_open_or_apply_calibration():
    window = MainWindow(identity=UserIdentity(1, "unknown", "unknown"))
    window._navigate("Kalibrasyon")
    assert window.pages.currentWidget() is window.radar
    window.calibration_view.apply()
    assert window.calibration_data is None
    assert "yetki" in window.calibration_view.calibrationStatus.text()
    window.close()


def test_active_analysis_keeps_calibration_and_video_unchanged(monkeypatch):
    from cezai.core.observers import ViolationSubject
    entered, release = Event(), Event()
    class SlowPipeline:
        def __init__(self):
            self.subject = ViolationSubject()
        def run(self, *, should_stop):
            entered.set()
            while not release.is_set():
                time.sleep(.001)
            if False:
                yield
    window = MainWindow(identity=UserIdentity(1, "admin", "admin"), analysis_factory=lambda path: SlowPipeline())
    view = window.calibration_view
    window._video_path = "synthetic.mp4"
    view.set_video("synthetic.mp4")
    view.set_frame("synthetic.mp4", np.zeros((100, 200, 3), np.uint8))
    points(view)
    view.widthInput.setValue(8)
    view.lengthInput.setValue(40)
    view.apply()
    saved = window.calibration_data
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: pytest.fail("video selection must be blocked"))
    try:
        window.start_processing()
        wait_for(entered.is_set)
        window._navigate("Kalibrasyon")
        view.clear_points()
        view.lengthInput.setValue(99)
        window.select_video()
        assert window.calibration_data is saved
        assert view.lengthInput.value() == 40
        assert not view.applyButton.isEnabled()
    finally:
        release.set()
        window.close()
        wait_for(lambda: not window.session.is_running)
        window.close()


def test_preview_decode_error_releases_reader_and_restores_controls(tmp_path, monkeypatch):
    class Reader:
        released = False
        def get_frame(self, index):
            raise RuntimeError("sentetik okuma hatası")
        def release(self):
            self.released = True
    reader = Reader()
    window = MainWindow(identity=UserIdentity(1, "admin", "admin"),
                        preview_pipeline_factory=lambda path: FirstFramePipeline(path, lambda path: reader))
    path = tmp_path / "selected.mp4"
    path.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    window.select_video()
    window._navigate("Kalibrasyon")
    wait_for(lambda: not window.preview_session.is_running)
    assert reader.released
    assert window.state == "error"
    assert "sentetik okuma hatası" in window.calibration_view.calibrationStatus.text()
    assert window.radar.selectButton.isEnabled()
    window.close()


def test_numeric_drag_and_four_decimal_calibration(view):
    points(view)
    view.pointIndex.setCurrentIndex(0)
    view.pointX.setValue(13.125)
    view.pointY.setValue(12.25)
    view.editButton.click()
    assert view.canvas.points[0] == (13.125, 12.25)
    view.widthInput.setValue(3.6576)
    view.lengthInput.setValue(4.2418)
    view.applyButton.click()
    assert (view.data.target_width_m, view.data.target_length_m) == (3.6576, 4.2418)
    canvas = view.canvas
    x, y, w, h = image_rect(canvas.width(), canvas.height(), 200, 100)
    start = QPoint(round(x + w * 13.125 / 200), round(y + h * 12.25 / 100))
    end = QPoint(round(x + w * .15), round(y + h * .2))
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    assert canvas.points[0] == pytest.approx((30, 20), abs=.5)
    assert view.data is None


@pytest.mark.parametrize("mode", ["success", "insufficient", "cancel", "obsolete", "error"])
def test_suggestion_session(mode, monkeypatch, tmp_path):
    from cezai.vision.auto_calibration import CalibrationSuggestion

    started, resume = Event(), Event()
    threads = []
    proposal = ((20, 10), (170, 10), (180, 90), (10, 90))

    def suggest(path, weights, *, should_stop, progress, reader_factory, scale_callback):
        threads.append(get_ident())
        progress(5, 30)
        started.set()
        assert resume.wait(4)
        if mode == "error":
            raise ValueError("sample failure")
        if mode == "insufficient":
            return CalibrationSuggestion(reason="İz bulunamadı")
        return CalibrationSuggestion(proposal, "Orta", "İki kenar")

    monkeypatch.setattr("cezai.ui.calibration_view.suggest_calibration", suggest)
    window = MainWindow(identity=UserIdentity(1, "user", "admin"))
    try:
        path = window._video_path = str(tmp_path / "road.mp4")
        view = window.calibration_view
        view.set_video(path)
        view.set_frame(path, np.zeros((100, 200, 3), np.uint8))
        points(view)
        view.widthInput.setValue(4)
        view.lengthInput.setValue(9)
        view.apply()
        old = view.data
        view.suggestButton.click()
        wait_for(started.is_set)
        assert threads[0] != get_ident() and not view.canvas.isEnabled()
        wait_for(lambda: view.suggestProgress.value() == 5)
        if mode == "cancel":
            view.cancelButton.click()
        if mode == "obsolete":
            window._video_path = str(tmp_path / "other.mp4")
        resume.set()
        wait_for(lambda: not window.preview_session.is_running)
        assert view.suggestButton.isEnabled() and view.cancelButton.isHidden()
        if mode == "success":
            assert view.canvas.points == proposal and window.calibration_data is None
            assert not view.applyButton.isEnabled()
            assert "Orta" in view.geometryLabel.text() and "İki kenar" in view.geometryLabel.text()
            assert view.widthInput.value() == view.lengthInput.value() == 0
        else:
            assert view.canvas.points == old.source_points and view.data is old
            assert view.widthInput.value() == 4 and view.lengthInput.value() == 9
    finally:
        resume.set()
        wait_for(lambda: not window.preview_session.is_running)
        window.close()


def test_selected_forward_slash_video_button_to_worker(monkeypatch, tmp_path):
    from cezai.vision.auto_calibration import CalibrationSuggestion
    path = tmp_path / "vehicles.mp4"
    path.touch()
    proposal = ((20, 10), (170, 10), (180, 90), (10, 90))
    started, resume = Event(), Event()
    def suggest(path, weights, *, should_stop, progress, reader_factory, scale_callback):
        progress(3, 10)
        started.set()
        assert resume.wait(4)
        return CalibrationSuggestion(proposal, "Orta", "Test geometrisi")
    monkeypatch.setattr("cezai.ui.calibration_view.suggest_calibration", suggest)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (path.as_posix(), ""))
    window = MainWindow(identity=UserIdentity(1, "admin", "admin"))
    try:
        window.select_video()
        view = window.calibration_view
        view.set_frame(str(path), np.zeros((100, 200, 3), np.uint8))
        view.suggestButton.click()
        wait_for(started.is_set)
        assert not view.suggestProgress.isHidden()
        wait_for(lambda: view.suggestProgress.value() == 3)
        resume.set()
        wait_for(lambda: not window.preview_session.is_running)
        assert view.canvas.points == proposal
        assert view.widthInput.value() == view.lengthInput.value() == 0
        assert view.pickButton.isEnabled()
        view.pointIndex.setCurrentIndex(0)
        assert view.pointX.value() == 20
        view.clearButton.click()
        assert view.pointX.value() == view.pointY.value() == 0
    finally:
        resume.set()
        window.preview_session.shutdown()
        window.close()
