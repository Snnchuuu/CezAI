"""Package 2 geometry, reference lifecycle and recording boundaries."""
from dataclasses import replace
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cezai.ui.main_window import MainWindow
from cezai.ui.auth import AuthService, AuthenticationError
from cezai.ui.calibration_view import CalibrationView
from cezai.ui.physical_scale import PhysicalReference, ReferenceCalibration, MeasurementArea, solve_scale
from src.database.connection import init_db
from src.database.models import UserORM, VehicleORM, VideoORM, ViolationORM
from src.database.security import hash_password


RECT = ((10, 10), (410, 10), (410, 210), (10, 210))
PERSPECTIVE = ((160, 35), (320, 52), (395, 250), (20, 201))


def ref(a, b, distance, verified=True):
    return PhysicalReference(a, b, distance, "Ölçüm" if verified else "Varsayım", verified)


@pytest.mark.parametrize("points", [RECT, PERSPECTIVE, ((100, 40), (280, 10), (390, 240), (15, 200))])
def test_metric_plane(points):
    plane = np.float32([(0, 0), (4, 0), (4, 10), (0, 10)])
    h = cv2.getPerspectiveTransform(plane, np.float32(points))
    refs = []
    for pair in [((.4, 2), (3.6, 3)), ((1, 1), (2, 9)), ((1, 5), (3, 5))]:
        a, b = cv2.perspectiveTransform(np.float32([pair]), h)[0]
        refs.append(ref(a, b, np.linalg.norm(np.subtract(*pair))))
    for count in (2, 3):
        result = solve_scale(points, refs[:count])
        assert result.status == "Doğrulanmış"
        # float32 OpenCV projection, sub-0.001% tolerance
        assert (result.width_m, result.length_m) == pytest.approx((4, 10), rel=1e-5)
        assert max(map(abs, result.residuals)) < 1e-5
        assert result.condition < 10


def test_rank_and_conflict():
    a, b, c, d = RECT
    horizontal = ref(a, b, 4)
    vertical = ref(b, c, 10)
    assert solve_scale(RECT, []).status == "Belirlenemedi"
    for refs in [[horizontal], [horizontal, ref(d, c, 4)]]:
        result = solve_scale(RECT, refs)
        assert result.width_m == pytest.approx(4, abs=1e-12) and result.length_m is None
    assert solve_scale(RECT, [vertical]).width_m is None
    assert solve_scale(RECT, [ref(a, c, 11)]).width_m is None
    for refs in [[horizontal, ref(d, c, 8)], [horizontal, vertical, ref(d, c, 12)],
                 [ref(a, c, 11), ref(b, d, 5)], [horizontal, ref(a, c, 2)],
                 [horizontal, ref(a, (410, 11), 4)]]:
        assert solve_scale(RECT, refs).status == "Çelişkili"
    assert solve_scale(RECT, [horizontal, ref(b, c, 10, False)]).status == "Tahmini"


@pytest.mark.parametrize("distance", [0, -2, np.nan, np.inf, True])
def test_bad_distance(distance):
    with pytest.raises(ValueError):
        ref(*RECT[:2], distance)


def test_invalid_segment_and_pixel_error():
    a, b, c, _ = RECT
    for other in [(11, 11), (415, 10), (np.nan, 10)]:
        with pytest.raises(ValueError):
            solve_scale(RECT, [ref(a, other, 4)])
    with pytest.raises(ValueError):
        PhysicalReference(a, b, 4, "Taşıt tavanı", True, on_road=False)
    with pytest.raises(ValueError, match="piksel"):
        solve_scale(RECT, [ref(a, (19, 10), .09), ref(b, c, 10)])
    result = solve_scale(RECT, [ref(a, (409, 10), 4), ref(b, (410, 209), 10)])
    assert result.width_m == pytest.approx(4*400/399, rel=1e-6)
    assert result.length_m == pytest.approx(10*200/199, rel=1e-6)


def test_immutable_reference_and_area():
    start = list(RECT[0])
    refs = [ref(start, RECT[1], 4), ref(*RECT[1:3], 10, False)]
    data = ReferenceCalibration("test.mp4", 500, 300, RECT, 4, 10, refs, "Yüksek")
    start.clear()
    refs.clear()
    assert data.references[0].start == RECT[0] and data.status == "Tahmini"
    assert data.sources == (("Ölçüm",), ("Varsayım",))
    assert np.allclose(np.array(data.matrix) @ data.inverse, np.eye(3))
    with pytest.raises(TypeError):
        data.matrix[0][0] = 2
    assert replace(data).reference_id != data.reference_id
    with pytest.raises(ValueError):
        replace(data, target_width_m=8)
    area = MeasurementArea(data.reference_id, 1, 1, 4, 6)
    assert (area.width_m, area.length_m) == (3, 5)


def test_distance_entry_edit_delete_invalidate(tmp_path):
    view = CalibrationView(lambda: True)
    path = str(tmp_path / "a.mp4")
    view.set_video(path)
    view.set_frame(path, np.zeros((300, 500, 3), np.uint8))
    for p in RECT:
        view.add_point(*p)

    def enter(value, index):
        dialog = QApplication.activeModalWidget()
        dialog.findChild(QDoubleSpinBox).setValue(value)
        dialog.findChild(QComboBox).setCurrentIndex(index)
        dialog.accept()

    def add(a, b, value, index):
        view.pickButton.click()
        view.canvas.point_selected.emit(*a)
        QTimer.singleShot(0, lambda: enter(value, index))
        view.canvas.point_selected.emit(*b)

    add(*RECT[:2], 4, 3)
    assert not view.applyButton.isEnabled() and view.widthInput.value() == 4
    add(*RECT[1:3], 10, 1)
    view.applyButton.click()
    assert view.data.status == "Tahmini" and view.widthInput.isReadOnly()
    QTimer.singleShot(0, lambda: enter(11, 3))
    view.changeButton.click()
    assert view.data is None and view.lengthInput.value() == 11
    view.applyButton.click()
    assert view.data.status == "Doğrulanmış"
    add(*RECT[2:], 9, 3)
    assert view.data is None and not view.applyButton.isEnabled()
    assert "Çelişkili" in view.scaleLabel.text()
    view.removeButton.click()
    view.applyButton.click()
    assert view.data.status == "Doğrulanmış"
    view.move_point(0, 11, 11)
    assert not view.data and not view.canvas.references and not view.widthInput.value()
    add(*RECT[1:3], 10, 1)
    view.set_video("b.mp4")
    assert view.referenceList.count() == 0 and not view.data
    view.close()


@pytest.mark.parametrize("estimated", [True, False])
def test_service_boundary(real_analysis_fixture, estimated):
    f = real_analysis_fixture
    data = ReferenceCalibration(**vars(f.calibration), manual_estimate=estimated)
    run = f.service.prepare(f.owner, str(f.path), data)
    listener = Mock()
    run.subject.attach(listener)
    frames = list(run.run(should_stop=lambda: False))
    assert frames[1].vehicles[0].measurement.display_speed
    assert all(r.released for r in f.readers)
    with f.sessions() as db:
        counts = [db.query(t).count() for t in (VideoORM, VehicleORM, ViolationORM)]
    if estimated:
        assert counts == [0, 0, 0] and not f.plates and run.evidence is None
        assert not any(x.violations for x in frames)
        assert not any(o.penalizable for x in frames for o in x.vehicles)
        assert not list(f.service.evidence_root.rglob("*"))
        listener.on_violation.assert_not_called()
    else:
        assert counts == [1, 2, 2]
    f.path.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        f.service.prepare(f.owner, str(f.path), data)


def test_public_demo_bootstrap(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "demo.db"))
    sessions = sessionmaker(bind=engine)
    auth = AuthService(sessions, lambda: init_db(engine))
    auth.initialize()
    assert auth.ensure_demo_admin() and not auth.ensure_demo_admin()
    owner = auth.authenticate("admin", "cezai")
    auth.validate_session(owner, "radar")
    with pytest.raises(AuthenticationError):
        auth.authenticate("admin", "wrong")
    with sessions() as db:
        user = db.query(UserORM).one()
        user.password_hash = hash_password("My-changed-test-password")
        db.commit()
    assert not auth.ensure_demo_admin()
    with pytest.raises(AuthenticationError):
        auth.authenticate("admin", "cezai")
    assert auth.authenticate("admin", "My-changed-test-password").can("radar")
    engine.dispose()


def test_other_admin_untouched(management_db):
    auth, _, sessions, owner = management_db
    assert not auth.ensure_demo_admin()
    with sessions() as db:
        assert db.query(UserORM).one().username == owner.username

def test_preview_worker_and_manual_provenance(real_analysis_fixture):
    f = real_analysis_fixture
    window = MainWindow(identity=f.owner, auth_service=f.auth, real_analysis_service=f.service)
    try:
        window._video_path = str(f.path)
        view = window.calibration_view
        view.set_video(str(f.path))
        view.set_frame(str(f.path), np.zeros((100, 100, 3), np.uint8))
        for p in f.calibration.source_points:
            view.add_point(*p)
        view.manualSource.setCurrentIndex(1)
        view.widthInput.setValue(20)
        view.lengthInput.setValue(100)
        view.apply()
        assert window.calibration_data.status == "Tahmini"
        window.start_processing()
        deadline = time.monotonic() + 5
        while window.session.is_running and time.monotonic() < deadline:
            QTest.qWait(5)
        assert window.state == "completed"
        assert "TAHMİNİ" in window.radar.modeBanner.text()
        assert "kayıt kapalı" in window.radar.alarmLabel.text()
        assert window.radar.violationTable.rowCount() == 0
        view.manualSource.setCurrentIndex(0)
        assert window.calibration_data is None and not view.widthInput.value()
        with f.sessions() as db:
            assert not db.query(VideoORM).count()
    finally:
        window.session.shutdown()
        window.close()


def test_collapsed_patch():
    with pytest.raises(ValueError, match="dar"):
        solve_scale(((0, 0), (200, 0), (201, 2), (0, 2)), ())


def test_uncertain_input_replaces_old_acceptance():
    view = CalibrationView(lambda: True)
    view.set_video("x.mp4")
    view.set_frame("x.mp4", np.zeros((300, 500, 3), np.uint8))
    for p in RECT:
        view.add_point(*p)
    refs = (ref(*RECT[:2], 4), ref(*RECT[1:3], 10))
    view._replace_references(refs)
    view.apply()
    assert view.data
    view._replace_references(refs + (ref(RECT[0], (11, 11), 2),))
    assert not view.data and not view.applyButton.isEnabled()
    view.removeButton.click()
    assert view.applyButton.isEnabled()
    view.close()
