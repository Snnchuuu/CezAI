from threading import Event
import time

import numpy as np
import pytest
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog

from cezai.core.observers import ViolationEvent, ViolationSubject
from cezai.core.pipeline import FrameResult, SpeedMeasurement, VehicleObservation
from test_workers import FakePipeline
from cezai.ui.main_window import MainWindow
from cezai.ui.radar_view import bgr_to_qimage
from cezai.ui.workers import WorkerError
from cezai.ui.auth import UserIdentity


def wait_for(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("UI operation did not finish")
        QTest.qWait(5)


@pytest.fixture
def window(qt_application):
    widget = MainWindow(identity=UserIdentity(1, "test_operator", "admin"))
    widget.show()
    QCoreApplication.processEvents()
    yield widget
    widget.close()
    wait_for(lambda: not widget.session.is_running and not widget.preview_session.is_running)
    widget.close()
    widget.deleteLater()
    QCoreApplication.processEvents()


def prepare_analysis(window, factory):
    window._video_path = "test.mp4"
    window.calibration_data = object()
    window._analysis_factory = lambda path: factory()
    window._refresh_controls()


def test_designer_smoke_and_navigation(window):
    assert window.windowTitle() == "CezAI | Radar Kontrol Merkezi"
    assert not window.radar.startButton.isEnabled()
    assert not window.radar.stopButton.isEnabled()
    assert "GERÇEK ANALİZ" in window.radar.modeBanner.text()
    assert window.sessionInfo.text() == "test_operator · Yönetici"
    window.calibrationNav.click()
    assert window.pages.currentWidget() is not window.radar
    assert window.placeholderTitle.text() == "Kalibrasyon"
    assert window.pages.currentWidget() is window.calibration_view
    window.radarNav.click()
    assert window.pages.currentWidget() is window.radar


def test_real_analysis_cannot_start_without_integration(window):
    assert not window.radar.startButton.isEnabled()
    assert "henüz" in window.radar.modeBanner.text()
    assert window.radar.limitValue.text() == "—"
    window.start_processing()
    assert not window.session.is_running
    assert "video seçimi ve kalibrasyon gerekiyor" in window.footerStatus.text()


def test_file_selection_starts_background_check_and_rejects_invalid_video(window, monkeypatch, tmp_path):
    path = tmp_path / "test_video.mp4"
    path.write_bytes(b"not a real video")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    window.radar.selectButton.click()
    assert window.radar.fileLabel.text() == path.name
    assert window.preview_session.is_running
    assert window.state == "preview_loading"
    wait_for(lambda: not window.preview_session.is_running)
    assert window.state == "error" and window.last_error
    assert not window.radar.startButton.isEnabled()  # a file alone is not calibration/video identity


def test_file_dialog_cancel_preserves_state(window, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    window.select_video()
    assert window.radar.fileLabel.text() == "Video seçilmedi"
    assert window.state == "idle"


def test_analysis_connects_worker_frames_violations_and_completion(window):
    prepare_analysis(window, lambda: FakePipeline(count=1))
    window.radar.startButton.click()
    assert not window.radar.startButton.isEnabled()
    assert window.radar.stopButton.isEnabled()
    assert not window.radar.selectButton.isEnabled()
    wait_for(lambda: window.state == "completed")
    assert window.radar.vehicleTable.rowCount() == 1
    assert window.radar.violationTable.rowCount() == 1
    assert window.radar.violationTable.item(0, 4).text() == "3.135,00 TL"
    assert "İhlal bildirimi" in window.radar.alarmLabel.text()
    assert "DB kaydı doğrulanmadı" in window.radar.alarmLabel.text()
    assert window.radar.startButton.isEnabled()
    assert not window.radar.stopButton.isEnabled()
    assert window.radar.videoLabel.pixmap() is not None


def test_bgr_conversion_is_detached_and_handles_strided_arrays():
    array = np.zeros((4, 8, 3), np.uint8)
    array[:] = (30, 20, 10)
    image = bgr_to_qimage(array[:, ::2])
    array[:] = 255
    color = image.pixelColor(0, 0)
    assert (color.red(), color.green(), color.blue()) == (10, 20, 30)
    assert image.width() == image.height() == 4


@pytest.mark.parametrize("frame", [np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3)),
                                   np.zeros((0, 2, 3), np.uint8)])
def test_invalid_images_are_rejected(frame):
    with pytest.raises(ValueError):
        bgr_to_qimage(frame)


def test_stale_speed_is_explicit_and_preview_preserves_aspect(window):
    observations = (
        VehicleObservation(1, "car", None, 100, SpeedMeasurement(130, False, False, "unrealistic_speed")),
        VehicleObservation(2, "truck", None, 90, SpeedMeasurement(None, False, False, "insufficient_data")),
    )
    window.radar.show_frame(FrameResult(5, .5, np.zeros((180, 640, 3), np.uint8), observations, ()))
    assert window.radar.vehicleTable.item(0, 3).text() == "130,00 (son)"
    assert window.radar.vehicleTable.item(0, 5).text() == "Ölçüm geçersiz"
    assert window.radar.vehicleTable.item(1, 3).text() == "—"
    assert window.radar.vehicleTable.item(1, 5).text() == "Güncel ölçüm yok"
    pixmap = window.radar.videoLabel.pixmap()
    assert pixmap.width() / pixmap.height() == pytest.approx(640 / 180, abs=.03)
    window.resize(1200, 850)
    QCoreApplication.processEvents()
    resized = window.radar.videoLabel.pixmap()
    assert resized.width() <= window.radar.videoLabel.width()
    assert resized.height() <= window.radar.videoLabel.height()


def test_error_is_visible_and_does_not_claim_database_success(window):
    prepare_analysis(window, FakePipeline)
    window._on_error(WorkerError("Test bağlantı hatası", "RuntimeError", "test traceback"))
    assert window.state == "error"
    assert "Test bağlantı hatası" in window.footerStatus.text()
    assert window.footerStatus.toolTip() == "test traceback"
    assert window.radar.alarmLabel.property("alarm") is True
    assert window.radar.startButton.isEnabled()


def test_worker_factory_error_restores_controls(window):
    def broken():
        raise RuntimeError("Analiz hazırlığı başarısız")
    prepare_analysis(window, broken)
    window.start_processing()
    wait_for(lambda: window.state == "error" and not window.session.is_running)
    assert "Analiz hazırlığı başarısız" in window.footerStatus.text()
    assert window.radar.startButton.isEnabled()
    assert not window.radar.stopButton.isEnabled()


def test_stop_and_close_remain_responsive_until_thread_finishes(window):
    entered, release = Event(), Event()
    class SlowPipeline:
        def __init__(self):
            self.subject = ViolationSubject()
        def run(self, *, should_stop):
            entered.set()
            while not release.is_set():
                time.sleep(.001)  # simulate one uninterruptible native call
            if False:
                yield
    prepare_analysis(window, SlowPipeline)
    try:
        window.start_processing()
        wait_for(entered.is_set)
        window.radar.stopButton.click()
        assert window.state == "stopping"
        assert "Durduruluyor" in window.footerStatus.text()
        assert not window.radar.startButton.isEnabled()
        assert not window.radar.stopButton.isEnabled()
        window.close()
        assert window.isVisible()  # close deferred, no blocking GUI wait
        assert "Pencere kapatılıyor" in window.footerStatus.text()
    finally:
        release.set()
    wait_for(lambda: not window.session.is_running and not window.isVisible())
    assert window.state == "stopped"


def test_violation_table_is_bounded_and_reset_clears_rows(window):
    for index in range(105):
        window.radar.show_violation(ViolationEvent(index, "car", 130, 100, 3135))
    assert window.radar.violationTable.rowCount() == 100
    assert window.radar.violationCount.text() == "105"
    window.radar.reset()
    assert window.radar.violationTable.rowCount() == 0
    assert window.radar.violationCount.text() == "0"
