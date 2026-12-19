from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog

from cezai.ui.auth import UserIdentity
from cezai.ui.calibration_cache import CalibrationCache
from cezai.ui.main_window import MainWindow
from cezai.ui.physical_scale import ReferenceCalibration, ScaleSolution, drag_bounds, project_area
from cezai.vision.auto_calibration import CalibrationSuggestion, recommend_area
from cezai.vision.speed_estimator import SpeedEstimator

Q = ((300, 200), (500, 200), (540, 430), (260, 430))
FULL = (0., 0., 6., 30.)


def reference(path="test.mp4"):
    return ReferenceCalibration(str(path), 900, 900, Q, 6., 30.,
                                automatic=ScaleSolution(6., 30., "Tahmini", width_range=(5, 7)))


def pixel(ref, x, y):
    a, b, z = np.array(ref.inverse) @ (x,y,1)
    return a/z, b/z


@pytest.mark.parametrize("handle", range(9))
def test_drag(handle):
    ref = reference()
    original = ref.matrix
    area = drag_bounds(ref, FULL, handle, pixel(ref, 2, 5), pixel(ref, 2.5, 7))
    assert sum(abs(a-b) > 1e-9 for a,b in zip(area,FULL)) == (2 if handle<4 else 1 if handle<8 else 4)
    project_area(ref, area)
    if handle == 8:
        assert (area[2]-area[0],area[3]-area[1]) == pytest.approx((6,30))
    for _ in range(100):
        assert drag_bounds(ref, FULL, handle, pixel(ref,2,5), pixel(ref,2,5)) == FULL
    assert ref.matrix == original and replace(ref,bounds=area).status == "Tahmini"


@pytest.mark.parametrize("bounds", [(0,0,9,30),(0,0,6,45),(0,0,9,45),(.5,1,6.5,31)])
def test_same_speed(bounds):
    ref = reference()
    changed = replace(ref,bounds=bounds)
    assert changed.matrix == ref.matrix
    assert changed.solution.width_range == (5,7)
    speeds = []
    for r in (ref,changed):
        estimator = SpeedEstimator(r.to_transformer(),30)
        speeds.append([estimator.update(7,pixel(ref,3,2+i*.4),i) for i in range(20)])
    assert speeds[0] == speeds[1] and speeds[0][-1] > 0


@pytest.mark.parametrize("bounds", [(0,0,0,1),(1,1,0,0),(-100,0,3,10),(0,0,1,1000),(0,0,.01,3)])
def test_reject_bounds(bounds):
    with pytest.raises(ValueError):
        project_area(reference(),bounds)


def test_rank_area():
    q = ((440,100),(460,100),(700,700),(200,700))
    proposal = CalibrationSuggestion(q, tracks=1)
    assert recommend_area(proposal, [], 1, np.array([900,900])).optimal == (0,0,1,1)
    trace = np.column_stack([np.arange(40),np.full(40,450),np.linspace(300,670,40),
                             np.ones(40),np.full(40,50)])
    result = recommend_area(proposal,[trace],1,np.array([900,900]))
    assert result.metrics[1][0] > result.metrics[0][0] and result.optimal[1] > 0


def test_cache_identity_integrity(tmp_path, monkeypatch):
    monkeypatch.setenv("CEZAI_CACHE_DIR",str(tmp_path/"cache"))
    model = tmp_path/"weights"
    model.write_bytes(b"weights")
    video = tmp_path/"test"
    video.write_bytes(b"content")
    reader = SimpleNamespace(width=900,height=900,fps=30,frame_count=100)
    def create():
        return CalibrationCache(str(video),model,reader,lambda:False)
    cache = create()
    cache.ai = CalibrationSuggestion(Q,tracks=1)
    cache.user = replace(reference(video),bounds=(0.,0.,5.,23.))
    cache.save()
    video = video.rename(tmp_path/"moved")
    loaded = create()
    assert loaded.read() and loaded.user.status == "Tahmini"
    assert loaded.user.bounds == cache.user.bounds and loaded.ai.points == Q
    original = cache.file.read_bytes()
    cache.file.write_bytes(b"{")
    assert not create().read()
    cache.file.write_bytes(original.replace("Tahmini".encode(),b"verified"))
    assert not create().read()
    cache.file.write_bytes(original)
    reader.width += 1
    assert not create().read()
    reader.width -= 1
    model.write_bytes(b"other")
    assert not create().read()
    model.write_bytes(b"weights")
    video.write_bytes(b"changed")
    assert not create().read()
    with pytest.raises(InterruptedError):
        CalibrationCache(str(video),model,reader,lambda:True)


def test_background_restart_and_history(tmp_path, monkeypatch):
    monkeypatch.setenv("CEZAI_CACHE_DIR", str(tmp_path/"cache"))
    path = tmp_path/"clip.mp4"
    path.write_bytes(b"nonempty")
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *a:(path.as_posix(),""))
    class Reader:
        width = height = 900
        fps, frame_count = 30, 100
        def __init__(self,*args): pass
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def get_frame(self,i): return np.zeros((900,900,3),np.uint8)
    from cezai.ui.calibration_view import FirstFramePipeline
    original = FirstFramePipeline.__init__
    monkeypatch.setattr(FirstFramePipeline,"__init__",lambda self,path,**kw:original(self,path,Reader,**kw))
    calls = []
    def suggest(*args,**kw):
        calls.append(1)
        return CalibrationSuggestion(Q,tracks=1,scale_estimate=reference().solution,optimal=(0,.1,1,1))
    monkeypatch.setattr("cezai.ui.calibration_view.suggest_calibration",suggest)
    for repeat in (False,True):
        w=MainWindow(identity=UserIdentity(1,"test","admin"))
        try:
            w.radar.selectButton.click()
            w.calibrationNav.click()
            for _ in range(500):
                if not w.preview_session.is_running: break
                QTest.qWait(5)
            v=w.calibration_view
            assert len(calls)==1 and not v.advanced.isChecked()
            assert v.lengthInput.value()==(30 if repeat else 27)
            v.history.actions()[0].trigger()
            assert v.lengthInput.value()==30
            v.applyButton.click()
            assert w.calibration_data.status=="Tahmini"
            v.advanced.click()
            v.pointIndex.setCurrentIndex(0)
            v.pointX.setValue(310)
            v.pointY.setValue(210)
            v.editButton.click()
            assert v.canvas.points[0] == (310,210) and not v.keep.isChecked()
            assert not w.calibration_data and not v.widthInput.value()
        finally:
            w.preview_session.shutdown()
            w.close()
