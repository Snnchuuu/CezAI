from pathlib import Path
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog

from cezai.ui.auth import UserIdentity
from cezai.ui.main_window import MainWindow
from cezai.ui.physical_scale import estimate_scale, _metric_ratio
from cezai.vision.auto_calibration import CalibrationSuggestion
from cezai.vision.homography import ViewTransformer


Q = ((100, 160), (300, 160), (300, 320), (100, 320))


def road(lanes=2, period=40, dash=10):
    frame = np.full((340, 400), 60, np.uint8)
    for x in np.linspace(100, 300, lanes+1).astype(int):
        if x in (100, 300):
            frame[:, x-2:x+3] = 220
        else:
            for y in range(4, 320, period):
                frame[y:y+dash, x-2:x+3] = 220
    return frame


def solve(frame, q=Q, vps=()):
    proposal = CalibrationSuggestion(q, tracks=2, vanishing_points=vps)
    return estimate_scale(proposal, (400, 340), [frame]*3).scale_estimate


@pytest.mark.parametrize("period,dash", [(40, 10), (30, 10), (50, 12)])
def test_distinct_paint_and_noise(period, dash):
    image = road(2, period, dash)
    image = cv2.add(image, np.random.default_rng(4).integers(0, 8, image.shape, dtype=np.uint8))
    result = solve(image)
    assert result.lanes == 2 and result.status == "Tahmini"
    for actual in (6.2, 7.2):
        assert result.width_range[0] <= actual <= result.width_range[1]
    assert result.length_range[0] < 9*160/period < result.length_range[1]
    assert result.length_range[1] < 16*160/period


def test_no_mark_single_and_conflict():
    assert solve(np.zeros_like(road())).width_m is None
    one = solve(road(1))
    assert one.width_m and not one.length_m
    image = road(3)
    image[:, 225:240] = road(3, 24, 6)[:, 225:240]
    assert solve(image).status == "Çelişkili"
    assert solve(road(3)).length_range == solve(road(2)).length_range


def test_perspective_and_degenerate_vps():
    view = ViewTransformer(Q, 1, 1)
    for v in [(), ((1, 0, 0), (0, 1, 0)), ((400, 170, 1), (500, 170, 1))]:
        assert _metric_ratio(view, (400, 340), v) is None
    # Pinhole camera, orthogonal columns with nonzero z.
    a = np.array([1., 0., .4])
    b = np.array([-.2, 1., .5])
    k = np.array([[300, 0, 200], [0, 300, 170], [0, 0, 1]])
    for length in (1., 1.5):
        h = k @ np.column_stack((a, b*length, [-.5, -.5, 3]))
        corners = cv2.perspectiveTransform(np.float64([[[0, 0], [1, 0], [1, 1], [0, 1]]]), h)[0]
        ratio = _metric_ratio(ViewTransformer(corners, 1, 1), (400, 340), (k@a, k@b))
        assert ratio[0] == pytest.approx(length*np.linalg.norm(b)/np.linalg.norm(a), rel=1e-5)


def test_worker_auto_scale(monkeypatch, tmp_path):
    path = tmp_path / "road.mp4"
    path.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (path.as_posix(), ""))
    def suggest(path, weights, *, scale_callback, **kwargs):
        return scale_callback(CalibrationSuggestion(Q, tracks=2), (400, 340), [road()]*3)
    monkeypatch.setattr("cezai.ui.calibration_view.suggest_calibration", suggest)
    window = MainWindow(identity=UserIdentity(1, "admin", "admin"))
    try:
        window.select_video()
        view = window.calibration_view
        view.set_frame(str(path), cv2.cvtColor(road(), cv2.COLOR_GRAY2BGR))
        view.suggestButton.click()
        deadline = time.monotonic()+5
        while window.preview_session.is_running and time.monotonic() < deadline:
            QTest.qWait(5)
        assert view.canvas.points == Q and not view.canvas.grab().isNull()
        assert view.widthInput.value() and view.lengthInput.value()
        assert "Tahmini" in view.scaleLabel.text()
        view.applyButton.click()
        assert view.data.status == "Tahmini" and view.data.automatic
        view.widthInput.stepUp()
        view.applyButton.click()
        assert view.data.status == "Tahmini" and not view.data.automatic
        view.set_video("new.mp4")
        assert not view.widthInput.value() and not view.lengthInput.value()
    finally:
        window.preview_session.shutdown()
        window.close()
