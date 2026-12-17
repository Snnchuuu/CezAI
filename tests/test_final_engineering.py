from dataclasses import replace

import numpy as np
import pytest

from cezai.ui.physical_scale import (
    GeometryPlane, ReferenceCalibration, ScaleSolution, bounded_drag, project_area,
)

QUAD = ((400, 400), (600, 400), (600, 600), (400, 600))


@pytest.mark.parametrize("width,length", [(4, 30), (4, None), (None, 30), (None, None)])
def test_expand_and_clip(width, length):
    plane = GeometryPlane(QUAD, 1000, 1000, ScaleSolution(width, length, "Belirlenemedi"))
    original = plane.matrix
    for i in range(9):
        x, y = ((-100, -100), (1100, -100), (1100, 1100), (-100, 1100),
                (500, -100), (1100, 500), (500, 1100), (-100, 500), (1100, 500))[i]
        bounds, points = bounded_drag(plane, plane.bounds, i, (500, 500), (x, y))
        assert min(bounds) < -.5 or max(bounds) > 1.5
        pixels = np.asarray(points)
        assert pixels.min() >= -.001 and pixels.max() < 1000
        assert pixels.min() < .1 or pixels.max() > 999.9
        active = plane.active(bounds)
        assert (active.width_m is None) == (width is None)
        assert (active.length_m is None) == (length is None)
        if i == 8:
            if width:
                assert active.width_m == pytest.approx(width, abs=1e-12)
            if length:
                assert active.length_m == pytest.approx(length, abs=1e-12)
        assert plane.matrix == original


def test_outlying_recording_gate():
    ref = ReferenceCalibration("video", 1000, 1000, QUAD, 4, 30)
    outside = replace(ref, bounds=(-4, -30, 8, 60))
    assert outside.status == "Tahmini"
    assert replace(outside, bounds=(0, 0, 4, 30)).status == "Doğrulanmış"
    assert ref.matrix == outside.matrix
    for invalid in [(0, 0, np.nan, 1), (0, 0, 1000, 1), (2, 2, 1, 1)]:
        with pytest.raises(ValueError):
            project_area(ref, invalid)


def test_bgr_buffer_detached_and_selection_tracks_id():
    from cezai.core.pipeline import FrameResult, VehicleObservation
    from cezai.ui.radar_view import RadarView, bgr_to_qimage
    from cezai.vision.speed_estimator import SpeedMeasurement

    frame = np.zeros((10, 15, 3), np.uint8)
    frame[0, 0] = (7, 29, 251)
    image = bgr_to_qimage(frame[:, ::2])
    frame.fill(0)
    assert image.pixelColor(0, 0).getRgb() == (251, 29, 7, 255)
    rows = tuple(VehicleObservation(i, "car", None, 70,
                 SpeedMeasurement(60., True, True, "ok"), True, False, None) for i in (1, 2))
    result = FrameResult(1, 0., frame, rows, (), 25, 100, 10)
    radar = RadarView()
    try:
        radar.show_frame(result)
        table = radar.vehicleTable
        cell = table.item(0, 0)
        table.selectRow(0)
        radar.show_frame(replace(result, vehicles=rows[::-1]))
        assert table.item(0, 0) is cell and cell.text() == "2"
        assert table.currentRow() == 1 and table.selectedItems()[0].text() == "1"
        radar.show_frame(replace(result, vehicles=rows[1:]))
        assert not table.selectedItems()
    finally:
        radar.close()


def test_archive_bulk_loads_video_names():
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import Session
    from cezai.ui.archive import ArchiveService
    from src.database.models import Base, VideoORM, VehicleORM, ViolationORM

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        for i in range(1, 503):
            db.add(VideoORM(id=i, filename=str(i)))
            db.add(VehicleORM(id=i, video_id=i, track_id=i))
            db.add(ViolationORM(vehicle_id=i))

        db.add(VehicleORM(id=503, track_id=503))
        db.add(ViolationORM(vehicle_id=503))
        db.commit()

    class Access:
        def session_scope(self):
            return Session(engine)

        def validate_session(self, *args):
            pass

        validate_in_session = validate_session

    queries = []
    event.listen(engine, "before_cursor_execute", lambda *args: queries.append(1))
    rows = ArchiveService(Access()).query(None, limit=None)
    assert len(queries) == 3
    assert len(rows) == 503
    for row in rows:
        assert row.video_filename == (str(row.track_id) if row.video_id else "Video bilgisi yok")
    engine.dispose()


def test_extrapolated_cache_cannot_record(real_analysis_fixture, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from cezai.ui.calibration_cache import CalibrationCache
    from cezai.vision.auto_calibration import CalibrationSuggestion
    from src.database.models import VideoORM, VehicleORM, ViolationORM

    f = real_analysis_fixture
    monkeypatch.setenv("CEZAI_CACHE_DIR", str(tmp_path / "cache"))
    q = ((35, 35), (65, 35), (65, 65), (35, 65))
    meta = SimpleNamespace(width=100, height=100, fps=30, frame_count=4)

    def cache():
        return CalibrationCache(str(f.path), f.path, meta, lambda: False)

    saved = cache()
    saved.ai = CalibrationSuggestion(q)
    saved.user = ReferenceCalibration(str(f.path), 100, 100, q, 10, 10, bounds=(-10, -10, 20, 20))
    saved.save()
    loaded = cache()
    assert loaded.read() and loaded.user.status == "Tahmini"
    run = f.service.prepare(f.owner, str(f.path), loaded.user)
    assert run.pipeline.preview_only and run.evidence is None
    assert not any(frame.violations for frame in run.run(should_stop=lambda: False))
    assert not f.plates
    with f.sessions() as db:
        assert not any(db.query(t).count() for t in (VideoORM, VehicleORM, ViolationORM))


def test_projection_pole_and_camera_horizon():
    q = ((450, 300), (550, 300), (700, 600), (300, 600))
    plane = GeometryPlane(q, 1000, 1000, ScaleSolution(None, None, "Belirlenemedi"))
    h = np.asarray(plane.inverse)
    pole = -h[2, 2] / h[2, 1]
    with pytest.raises(ValueError, match="Ufuk"):
        project_area(plane, (0., 0., 1., pole))
    # A single mouse event may jump past the vanishing line.
    bounds, points = bounded_drag(plane, plane.bounds, 4, (500, 300), (500, 0))
    assert bounds[1] < 0
    assert 200 < points[0][1] < 300
    assert np.isfinite(points).all()
