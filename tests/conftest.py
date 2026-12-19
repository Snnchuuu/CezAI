"""One widget-capable Qt app also serves the existing QCore worker tests."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFontDatabase


@pytest.fixture(scope="session", autouse=True)
def qt_application():
    app = QApplication.instance() or QApplication([])
    # Windows offscreen platform has no system font discovery; native UI does.
    if not QFontDatabase.families():
        for name in ("segoeui.ttf", "segoeuib.ttf"):
            font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
            if font.exists():
                QFontDatabase.addApplicationFont(str(font))
    app.setQuitOnLastWindowClosed(False)
    yield app


@pytest.fixture
def management_db(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.database.connection import init_db
    from cezai.ui.auth import AuthService
    from cezai.ui.admin_service import AdminService
    engine = create_engine("sqlite:///" + str(tmp_path / "management.db"),
                           connect_args={"check_same_thread": False})
    sessions = sessionmaker(bind=engine)
    auth = AuthService(sessions, lambda: init_db(engine))
    auth.initialize()
    owner = auth.create_first_admin("owner", "Test-icin-uzun-parola!")
    yield auth, AdminService(auth), sessions, owner
    engine.dispose()


@pytest.fixture
def real_analysis_fixture(management_db, tmp_path):
    """Real pipeline/ORM with synthetic frames and public fake model APIs."""
    from threading import get_ident
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    from cezai.ui.analysis import RealAnalysisService
    from cezai.ui.calibration import CalibrationData
    from cezai.ui.admin_service import AnalysisConfiguration
    from cezai.penalty.policy import PenaltyPolicy, PenaltyTier
    from cezai.core.pipeline import SpeedMeasurement
    from cezai.vision.tracker import TrackedVehicle
    auth, admin, sessions, owner = management_db
    admin.save_configuration(owner, AnalysisConfiguration(
        {"car": 100, "truck": 80, "bus": 90, "motorcycle": 95},
        PenaltyPolicy((PenaltyTier(10, 900.5, 4, True), PenaltyTier(30, 2000, 10, True)))))
    path = tmp_path / "synthetic.mp4"
    path.touch()  # no codec/video data is needed by the injected reader
    calibration = CalibrationData(str(path), 100, 100, ((0, 0), (99, 0), (99, 99), (0, 99)), 20, 100)
    state = SimpleNamespace(auth=auth, admin=admin, sessions=sessions, owner=owner, path=path,
                            calibration=calibration, readers=[], trackers=[], plates=[], threads=[],
                            overrides={}, confirmed=True, frame_count=4, measurements=[])
    class Reader:
        width = height = 100
        fps = 10
        def __init__(self, path):
            self.released = False
            state.readers.append(self)
        def read_frames(self):
            for index in range(state.frame_count):
                yield index, np.full((100, 100, 3), index, np.uint8)
        def release(self):
            self.released = True
    class Tracker:
        def __init__(self):
            state.trackers.append(self)
            state.threads.append(get_ident())
        def track(self, frame):
            return [TrackedVehicle(1, (10, 10, 30, 40), .9, 2, "car"),
                    TrackedVehicle(2, (50, 20, 70, 50), .9, 7, "truck")]
        def draw_tracks(self, frame, tracks):
            return frame.copy()
    class Plates:
        def __init__(self):
            self.last = {}
            state.plates.append(self)
        def update(self, track_id, frame, bbox, index):
            self.last[track_id] = index
            return "06 ABC 123" if track_id == 1 else "34 AB 123"
        def is_confirmed(self, track_id):
            return state.confirmed or self.last[track_id] >= 2
        def clear_track(self, track_id):
            self.last.pop(track_id, None)
    class Measurements:
        def __init__(self, view, fps):
            self.view, self.fps = view, fps
            state.measurements.append(self)
        def update(self, track_id, point, frame_idx):
            if (track_id, frame_idx) in state.overrides:
                return state.overrides[track_id, frame_idx]
            if frame_idx == 0:
                return SpeedMeasurement(None, False, False, "insufficient_data")
            return SpeedMeasurement(115 if track_id == 1 else 95, True, True, "measured")
        def clear_track(self, track_id):
            pass
    state.resources = SimpleNamespace(check=Mock())
    state.service = RealAnalysisService(auth, evidence_root=tmp_path / "evidence",
        resources=state.resources, reader_factory=Reader, tracker_factory=Tracker,
        plate_reader_factory=Plates, measurement_factory=Measurements)
    return state
