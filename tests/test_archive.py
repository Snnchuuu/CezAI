from datetime import datetime, timedelta
from threading import Event
import time

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtCore import QDateTime
from sqlalchemy import text

from cezai.ui.analysis import EvidenceStore
from cezai.ui.archive import ArchiveService
from cezai.ui.archive_view import ArchiveView
from cezai.ui.auth import AuthStorageError, UserIdentity
from cezai.ui.application import ApplicationController
from src.database.models import ViolationORM


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("archive operation timed out")
        QTest.qWait(5)


def seed(fixture):
    when = datetime(2026, 12, 10, 10, 0)
    run = fixture.service.prepare(fixture.owner, str(fixture.path), fixture.calibration)
    run.pipeline.clock = lambda: when
    list(run.run(should_stop=lambda: False))
    return when


def test_archive_detached_rows_combined_plate_and_date_filters(real_analysis_fixture):
    f = real_analysis_fixture
    when = seed(f)
    service = ArchiveService(f.auth)
    rows = service.query(f.owner)
    assert len(rows) == 2
    assert {row.vehicle_type for row in rows} == {"car", "truck"}
    assert all(row.video_filename == str(f.path.resolve()) and row.timestamp == when for row in rows)
    assert all(row.fine_amount == 900.5 and row.penalty_points == 4 for row in rows)
    assert len(service.query(f.owner, "ABC", when, when)) == 1
    assert service.query(f.owner, "ABC", when + timedelta(seconds=1), when + timedelta(days=1)) == ()
    with pytest.raises(ValueError):
        service.query(f.owner, "", when + timedelta(days=1), when)
    with pytest.raises(PermissionError):
        service.query(UserIdentity(f.owner.user_id, "owner", "unknown"))


def test_operator_can_read_archive_and_unknown_identity_cannot(management_db):
    auth, admin, _, owner = management_db
    with pytest.raises(ValueError, match='Admin'):
        admin.create_user(owner, 'operator1', 'Test-icin-uzun-parola!', 'operator')
    for identity in (UserIdentity(owner.user_id, 'retired', 'operator'), None):
        with pytest.raises(PermissionError): ArchiveService(auth).query(identity)


def test_archive_view_filters_detail_and_missing_evidence(real_analysis_fixture):
    f = real_analysis_fixture
    when = seed(f)
    store = EvidenceStore(f.service.evidence_root)
    view = ArchiveView(ArchiveService(f.auth), lambda: f.owner, store)
    try:
        view.reload()
        wait_for(lambda: not view.busy)
        assert view.archiveTable.rowCount() == 2
        view.archiveTable.selectRow(0)
        assert view._image is not None
        row = view._rows[0]
        store.resolve(row.evidence_path).unlink()
        view.show_selection()
        assert "bulunamadı" in view.evidenceLabel.text()
        view.plateFilter.setText("ABC")
        view.searchButton.click()
        wait_for(lambda: not view.busy)
        assert view.archiveTable.rowCount() == 1
        assert view.archiveTable.item(0, 4).text() == "06 ABC 123"
        view.dateFilter.setChecked(True)
        view.startDate.setDateTime(QDateTime(when + timedelta(seconds=1)))
        view.endDate.setDateTime(QDateTime(when + timedelta(days=1)))
        view.reload()
        wait_for(lambda: not view.busy)
        assert view.archiveTable.rowCount() == 0
        assert "0 kayıt yüklendi" in view.archiveStatus.text()
    finally:
        view.shutdown()
        view.close()


def test_database_error_is_not_displayed_as_empty_archive(real_analysis_fixture):
    f = real_analysis_fixture
    with f.sessions() as session:
        session.execute(text("DROP TABLE violations"))
        session.commit()
    service = ArchiveService(f.auth)
    with pytest.raises(AuthStorageError):
        service.query(f.owner)
    view = ArchiveView(service, lambda: f.owner, EvidenceStore(f.service.evidence_root))
    try:
        view.reload()
        wait_for(lambda: not view.busy)
        assert "yüklenemedi" in view.archiveStatus.text()
        assert "0 kayıt" not in view.archiveStatus.text()
    finally:
        view.shutdown()
        view.close()


def test_unreadable_plate_is_displayed_as_unreadable(real_analysis_fixture):
    f = real_analysis_fixture
    f.confirmed = False
    seed(f)
    view = ArchiveView(ArchiveService(f.auth), lambda: f.owner, EvidenceStore(f.service.evidence_root))
    try:
        view.reload()
        wait_for(lambda: not view.busy)
        assert all(view.archiveTable.item(row, 4).text() == "Okunamadı" for row in range(2))
    finally:
        view.shutdown()
        view.close()


def test_logout_waits_for_inflight_archive_query(management_db):
    auth, _, _, owner = management_db
    controller = ApplicationController(auth)
    controller._authenticated(owner)
    window = controller.main_window
    entered, release = Event(), Event()
    class SlowArchive:
        def query(self, *args):
            entered.set()
            while not release.is_set():
                time.sleep(.001)
            return ()
    window.archive_view.service = SlowArchive()
    try:
        window.archiveNav.click()
        wait_for(entered.is_set)
        window.logout()
        assert controller.main_window is window
        assert window.archive_view.busy
    finally:
        release.set()
    wait_for(lambda: controller.main_window is None)
    assert controller.login.isVisible()
    controller.login.hide()
