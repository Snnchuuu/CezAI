from contextlib import closing
from datetime import datetime
from pathlib import Path
from threading import get_ident
import time
from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6.QtTest import QTest
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError

from cezai.core.pipeline import SpeedMeasurement
from cezai.ui.analysis import EvidenceStore, ModelResources
from cezai.ui.calibration import CalibrationData
from cezai.ui.main_window import MainWindow
from cezai.ui.demo import DemoPipeline
from cezai.ui.application import ApplicationController
from src.database.models import VideoORM, VehicleORM, ViolationORM, SystemSettingsORM


def run_fixture(fixture):
    run = fixture.service.prepare(fixture.owner, str(fixture.path), fixture.calibration)
    return run, list(run.run(should_stop=lambda: False))


def test_end_to_end_uses_real_ids_policy_calibration_and_persists_evidence(real_analysis_fixture):
    f = real_analysis_fixture
    run = f.service.prepare(f.owner, str(f.path), f.calibration)
    when = datetime(2026, 12, 10, 12, 34, 56, 123456)
    run.pipeline.clock = lambda: when
    frames = list(run.run(should_stop=lambda: False))
    assert not frames[0].violations
    events = frames[1].violations
    assert len(events) == 2
    assert all(isinstance(e.database_record_id, int) for e in events)
    assert run.pipeline.view.target_width_m == 20 and run.pipeline.view.target_length_m == 100
    assert run.pipeline.speed_limits["truck"] == 80
    assert all(e.fine_amount == 900.5 and e.penalty_points == 4 for e in events)
    with f.sessions() as session:
        assert session.query(VideoORM).count() == 1
        assert session.query(VehicleORM).count() == 2
        records = session.query(ViolationORM).all()
        assert len(records) == 2
        assert all(row.vehicle.video_id == run.pipeline.video_id and row.timestamp == when for row in records)
        assert {row.vehicle.plate_number for row in records} == {"06 ABC 123", "34 AB 123"}
        for row in records:
            path = run.evidence.resolve(row.evidence_image_path)
            assert path.is_file() and path.stat().st_size > 0
            assert not Path(row.evidence_image_path).is_absolute()
    assert all(reader.released for reader in f.readers)


def test_repeated_video_gets_independent_rows_trackers_ocr_and_measurements(real_analysis_fixture):
    f = real_analysis_fixture
    first, _ = run_fixture(f)
    second, _ = run_fixture(f)
    assert first.pipeline.video_id != second.pipeline.video_id
    assert first.pipeline.strategy is not second.pipeline.strategy
    assert f.trackers[0] is not f.trackers[1] and f.plates[0] is not f.plates[1]
    assert f.measurements[0] is not f.measurements[1]
    with f.sessions() as session:
        assert session.query(VideoORM).count() == 2
        assert session.query(ViolationORM).count() == 4
        vehicles = session.query(VehicleORM).filter_by(track_id=1).all()
        assert len(vehicles) == 2 and vehicles[0].video_id != vehicles[1].video_id
        paths = [row.evidence_image_path for row in session.query(ViolationORM).all()]
        assert len(set(paths)) == 4


def test_invalid_stale_measurements_never_persist(real_analysis_fixture):
    f = real_analysis_fixture
    for track_id in (1, 2):
        for frame_idx in range(4):
            f.overrides[track_id, frame_idx] = SpeedMeasurement(200, False, False, "unrealistic_speed")
    _, frames = run_fixture(f)
    assert not any(frame.violations for frame in frames)
    with f.sessions() as session:
        assert session.query(ViolationORM).count() == 0
    assert not list(f.service.evidence_root.rglob("*.jpg"))


def test_unconfirmed_and_late_plate_remains_none_in_original_record(real_analysis_fixture):
    f = real_analysis_fixture
    f.confirmed = False
    _, frames = run_fixture(f)
    assert frames[1].violations[0].license_plate is None
    assert frames[-1].vehicles[0].license_plate == "06 ABC 123"
    with f.sessions() as session:
        assert all(row.vehicle.plate_number is None for row in session.query(ViolationORM).all())
        assert session.query(ViolationORM).count() == 2


def test_commit_failure_stops_notifications_and_removes_unreferenced_evidence(real_analysis_fixture, monkeypatch):
    f = real_analysis_fixture
    run = f.service.prepare(f.owner, str(f.path), f.calibration)
    notification = Mock()
    run.subject.attach(notification)
    def failing_factory():
        session = f.sessions()
        def fail(session):
            raise SQLAlchemyError("synthetic commit failure")
        event.listen(session, "before_commit", fail)
        return session
    monkeypatch.setattr(f.auth, "_session_factory", failing_factory)
    with pytest.raises(SQLAlchemyError):
        list(run.run(should_stop=lambda: False))
    notification.on_violation.assert_not_called()
    assert all(reader.released for reader in f.readers)
    assert not list(f.service.evidence_root.rglob("*.jpg"))
    with f.sessions() as session:
        assert session.query(ViolationORM).count() == 0


def test_image_encoding_failure_never_creates_violation(real_analysis_fixture, monkeypatch):
    import cezai.ui.analysis as module
    f = real_analysis_fixture
    monkeypatch.setattr(module.cv2, "imencode", lambda *args: (False, np.array([], np.uint8)))
    with pytest.raises(OSError, match="kodlanamadı"):
        run_fixture(f)
    with f.sessions() as session:
        assert session.query(ViolationORM).count() == 0


def test_image_filesystem_write_failure_is_not_reported_as_evidence(real_analysis_fixture, monkeypatch):
    f = real_analysis_fixture
    original = Path.open
    def fail_jpg(path, *args, **kwargs):
        if path.suffix == ".jpg":
            raise OSError("synthetic disk full")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", fail_jpg)
    with pytest.raises(OSError, match="disk full"):
        run_fixture(f)
    with f.sessions() as session:
        assert session.query(ViolationORM).count() == 0
    assert not list(f.service.evidence_root.rglob("*.jpg"))


def test_unknown_database_cleanup_state_keeps_file_and_original_error(real_analysis_fixture, monkeypatch):
    from src.database.repository import SqlAlchemyViolationRepository
    f = real_analysis_fixture
    def fail_write(*args, **kwargs):
        raise RuntimeError("original database failure")
    def fail_lookup(*args):
        raise SQLAlchemyError("database state unavailable")
    monkeypatch.setattr(SqlAlchemyViolationRepository, "add_violation", fail_write)
    monkeypatch.setattr(SqlAlchemyViolationRepository, "get_by_evidence_path", fail_lookup)
    with pytest.raises(RuntimeError, match="original database failure") as caught:
        run_fixture(f)
    assert list(f.service.evidence_root.rglob("*.jpg"))
    assert "temizleme" in caught.value.__notes__[0]


def test_evidence_paths_cannot_escape_storage_root(tmp_path):
    store = EvidenceStore(tmp_path / "evidence")
    with pytest.raises(ValueError):
        store.resolve("../outside.jpg")


def test_ambiguous_post_commit_error_keeps_referenced_evidence(real_analysis_fixture, monkeypatch):
    from src.database.repository import SqlAlchemyViolationRepository
    f = real_analysis_fixture
    original = SqlAlchemyViolationRepository.add_violation
    def committed_then_failed(self, **kwargs):
        original(self, **kwargs)
        raise RuntimeError("synthetic refresh failed after commit")
    monkeypatch.setattr(SqlAlchemyViolationRepository, "add_violation", committed_then_failed)
    with pytest.raises(RuntimeError, match="after commit"):
        run_fixture(f)
    with f.sessions() as session:
        record = session.query(ViolationORM).one()
        assert EvidenceStore(f.service.evidence_root).resolve(record.evidence_image_path).is_file()


@pytest.mark.parametrize("condition", ["missing_file", "wrong_calibration", "dimensions", "models", "revoked", "missing_configuration"])
def test_preconditions_fail_before_video_record(real_analysis_fixture, condition):
    f = real_analysis_fixture
    calibration = f.calibration
    if condition == "missing_file":
        f.path.unlink()
    elif condition == "wrong_calibration":
        calibration = CalibrationData("another.mp4", 100, 100, calibration.source_points, 20, 100)
    elif condition == "dimensions":
        calibration = CalibrationData(str(f.path), 200, 100, calibration.source_points, 20, 100)
    elif condition == "models":
        f.resources.check.side_effect = ValueError("local models missing")
    elif condition == "missing_configuration":
        from cezai.ui.admin_service import CONFIGURATION_KEY
        with f.sessions() as session:
            session.query(SystemSettingsORM).filter_by(setting_key=CONFIGURATION_KEY).delete()
            session.commit()
    else:
        f.auth.revoke(f.owner)
    with pytest.raises((ValueError, PermissionError)):
        f.service.prepare(f.owner, str(f.path), calibration)
    with f.sessions() as session:
        assert session.query(VideoORM).count() == 0
    assert all(reader.released for reader in f.readers)


def test_missing_models_checked_without_download(tmp_path):
    resources = ModelResources(tmp_path / "vehicle.pt", tmp_path / "plate.pt", tmp_path / "ocr")
    with pytest.raises(ValueError, match="otomatik indirme yapılmaz"):
        resources.check()
    assert list(tmp_path.iterdir()) == []


def test_safe_stop_releases_reader_and_does_not_emit_more_events(real_analysis_fixture):
    f = real_analysis_fixture
    run = f.service.prepare(f.owner, str(f.path), f.calibration)
    stop = [False]
    with closing(run.run(should_stop=lambda: stop[0])) as frames:
        next(frames)
        stop[0] = True
        assert list(frames) == []
    assert all(reader.released for reader in f.readers)


def test_main_window_runs_preparation_in_worker_and_reports_real_db_id(real_analysis_fixture):
    f = real_analysis_fixture
    window = MainWindow(identity=f.owner, auth_service=f.auth, real_analysis_service=f.service)
    window._video_path = str(f.path)
    window.calibration_data = f.calibration
    window.radar.modeCombo.setCurrentIndex(1)
    thread_id = get_ident()
    try:
        assert window.radar.startButton.isEnabled()
        window.start_processing()
        deadline = time.monotonic() + 5
        while window.session.is_running and time.monotonic() < deadline:
            QTest.qWait(5)
        assert window.state == "completed"
        assert f.threads and all(value != thread_id for value in f.threads)
        assert "DB kaydı #" in window.radar.alarmLabel.text()
        assert "doğrulandı" in window.radar.alarmLabel.text()
    finally:
        window.session.shutdown()
        window.close()


def test_demo_never_calls_real_service_or_creates_database_records(real_analysis_fixture):
    f = real_analysis_fixture
    window = MainWindow(identity=f.owner, auth_service=f.auth, real_analysis_service=f.service,
                        demo_factory=lambda: DemoPipeline(20, .001))
    try:
        window.start_processing()
        deadline = time.monotonic() + 5
        while window.session.is_running and time.monotonic() < deadline:
            QTest.qWait(5)
        assert window.state == "completed"
        f.resources.check.assert_not_called()
        with f.sessions() as session:
            assert session.query(VideoORM).count() == session.query(ViolationORM).count() == 0
        assert not f.service.evidence_root.exists()
        assert "DB kaydı doğrulanmadı" in window.radar.alarmLabel.text()
    finally:
        window.session.shutdown()
        window.close()


def test_logout_stops_real_run_and_leaves_no_unreferenced_evidence(real_analysis_fixture):
    f = real_analysis_fixture
    f.frame_count = 10000
    controller = ApplicationController(f.auth, window_factory=lambda **kwargs: MainWindow(
        real_analysis_service=f.service, **kwargs))
    controller._authenticated(f.owner)
    window = controller.main_window
    window._video_path = str(f.path)
    window.calibration_data = f.calibration
    window.radar.modeCombo.setCurrentIndex(1)
    window.start_processing()
    deadline = time.monotonic() + 5
    while len(f.readers) < 2 and time.monotonic() < deadline:
        QTest.qWait(5)
    assert window.session.is_running
    window.logout()
    while controller.main_window is not None and time.monotonic() < deadline:
        QTest.qWait(5)
    assert controller.main_window is None
    assert all(reader.released for reader in f.readers)
    with f.sessions() as session:
        referenced = {r.evidence_image_path for r in session.query(ViolationORM).all()}
    files = {path.relative_to(f.service.evidence_root).as_posix() for path in f.service.evidence_root.rglob("*.jpg")}
    assert files == referenced
    controller.login.hide()
