import json
import hmac
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest

from cezai.ui.calibration_cache import CalibrationCache, encode
from cezai.ui.calibration_view import CalibrationView
from cezai.ui.calibration import image_rect
from cezai.ui.physical_scale import GeometryPlane, ScaleSolution, drag_bounds, project_area
from cezai.vision.auto_calibration import CalibrationSuggestion, load_inference
from cezai.ui.auth import UserIdentity
from cezai.ui.main_window import MainWindow

Q = ((300,200),(500,200),(540,430),(260,430))
CASES = [(4,30),(4,None),(None,30),(None,None)]


def scale(w,l):
    return ScaleSolution(w,l,"Tahmini" if w and l else "Belirlenemedi",
                         width_range=(3,5) if w else (),length_range=(25,35) if l else (),
                         details="Deney")


@pytest.mark.parametrize("w,l",CASES)
def test_normalized_handles(w,l):
    ref=GeometryPlane(Q,900,900,scale(w,l))
    def pixel(u,v):
        x,y,z=np.asarray(ref.inverse)@[u,v,1]
        return x/z,y/z
    for i in range(9):
        b=drag_bounds(ref,ref.bounds,i,pixel(.5,.5),pixel(.6,.6))
        project_area(ref,b)
        assert ref.active(b).width_m is None if w is None else ref.active(b).width_m>0
        assert ref.active(b).length_m is None if l is None else ref.active(b).length_m>0
        for _ in range(50):
            assert drag_bounds(ref,ref.bounds,i,pixel(.5,.5),pixel(.5,.5))==ref.bounds
    grown=ref.active((0,0,1.5,1.5))
    assert grown.width_m==(6 if w else None)
    assert grown.length_m==(45 if l else None)
    assert grown.width_range==((4.5,7.5) if w else ())
    assert ref.active((.1,.1,1.1,1.1))==ref.solution
    with pytest.raises(ValueError):
        project_area(ref,(0,0,1,3))


@pytest.mark.parametrize("w,l",CASES)
def test_partial_qt(w,l,tmp_path):
    view=CalibrationView(lambda:True)
    path=str(tmp_path/"source.mp4")
    view.resize(1100,900)
    view.set_video(path)
    view.set_frame(path,np.zeros((900,900,3),np.uint8))
    view.show()
    view.show_suggestion(CalibrationSuggestion(Q,tracks=2,scale_estimate=scale(w,l)))
    QTest.qWait(10)
    c=view.canvas
    try:
        for i in (0,5,8):
            x,y,b,h=image_rect(c.width(),c.height(),900,900)
            points=np.asarray(c.points)
            a,d=points[0] if i==0 else points[1:3].mean(0) if i==5 else points.mean(0)
            pt=QPoint(round(x+a*b/900),round(y+d*h/900))
            old=c.dynamic
            QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=pt)
            QTest.mouseMove(c,pt+QPoint(6,4))
            QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=pt+QPoint(6,4))
            assert c.dynamic and c.dynamic!=old
            assert bool(view.widthInput.value())==bool(w)
            assert bool(view.lengthInput.value())==bool(l)
        if not (w and l):
            assert not view.applyButton.isEnabled()
            view.apply()
            assert not view.data
        corners=np.array(c.points)
        if not w:view.widthInput.setValue(5)
        if not l:view.lengthInput.setValue(27)
        view.applyButton.click()
        assert view.data.status=="Tahmini"
        assert np.allclose(corners,c.points,atol=.001)
        if not w: assert view.data.bounds[2]-view.data.bounds[0]==pytest.approx(5)
        if not l: assert view.data.bounds[3]-view.data.bounds[1]==pytest.approx(27)
    finally:
        view.close()


@pytest.mark.parametrize("w,l",CASES)
def test_draft_restart(w,l,tmp_path,monkeypatch):
    monkeypatch.setenv("CEZAI_CACHE_DIR",str(tmp_path))
    path=tmp_path/"clip"
    path.write_bytes(b"demo")
    def cache():
        return CalibrationCache(str(path),path,SimpleNamespace(width=900,height=900,fps=30,frame_count=90),lambda:False)
    c=cache()
    c.ai=CalibrationSuggestion(Q,scale_estimate=scale(w,l))
    c.draft=GeometryPlane(Q,900,900,scale(w,l),(.1,.2,.9,1.))
    c.save()
    second=cache()
    assert second.read()
    assert second.draft.active(second.draft.bounds)==c.draft.active(c.draft.bounds)
    assert second.draft.matrix==c.draft.matrix


def test_legacy_user_retained(tmp_path,monkeypatch):
    monkeypatch.setenv("CEZAI_CACHE_DIR",str(tmp_path))
    path=tmp_path/"clip"
    path.write_bytes(b"demo")
    def cache():
        return CalibrationCache(str(path),path,SimpleNamespace(width=900,height=900,fps=30,frame_count=90),lambda:False)
    c=cache()
    c.ai=CalibrationSuggestion(Q)
    c.user=GeometryPlane(Q,900,900,scale(4,30)).complete(str(path),"Orta",(0,0,1,1),True)
    c.save()
    raw=json.loads(c.file.read_bytes())
    raw.pop("signature")
    raw.pop("draft")
    raw["meta"]["version"]="1/combined-1"
    raw["signature"]=hmac.digest(c.key,encode(raw),"sha256").hex()
    c.file.unlink()
    c.legacy.write_bytes(encode(raw))
    new=cache()
    assert not new.read() and new.user.status=="Tahmini"
    new.save()
    assert c.legacy.read_bytes()==encode(raw)
    assert c.file.is_file()
    c.file.unlink()  # Exercise the legacy path without the migrated v2 copy.
    c.legacy.write_bytes(encode(dict(raw, signature="invalid")))
    bad=cache()
    assert not bad.read() and bad.warning and not bad.user


def test_cuda_fallback(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(torch.cuda,"init",lambda:None)
    calls=[]
    def model(device):
        calls.append(device)
        if device=="cuda":raise RuntimeError("CUDA out of memory")
        return device
    assert load_inference(model)=="cpu" and calls==["cuda","cpu"]
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    assert load_inference(model)=="cpu"


def test_help_and_layout():
    w=MainWindow(identity=UserIdentity(1,"test","admin"))
    try:
        for widget in [w.calibration_view.keep,w.radar.onlyROI,w.admin_view.tiersTitle]:
            assert "ⓘ" in widget.text() and widget.toolTip()
        for widget in [w.archive_view.clearArchive,w.report_view.pdfButton,w.radar.startButton]:
            assert widget.toolTip()
        w.show()
        w.calibrationNav.click()
        for size in [(1280,800),(1600,1000)]:
            w.resize(*size)
            QTest.qWait(10)
            v=w.calibration_view
            for visible in [True,False]:
                v.advanced.setChecked(visible)
                QTest.qWait(5)
                assert v.canvas.height()>=200
                assert not v.keep.geometry().intersects(v.applyButton.geometry())
    finally:
        w.close()


@pytest.mark.parametrize("offset", [0, 3, 18])
def test_repeated_lane_core(offset):
    from cezai.ui.physical_scale import estimate_scale
    frame = np.full((340, 400), 60, np.uint8)
    for x in (100, 195 + offset, 290, 320):
        for y in range(4, 320, 40):
            frame[y:y+10, x-2:x+3] = 220
    quad = ((100,160),(300,160),(300,320),(100,320))
    proposal = CalibrationSuggestion(quad, tracks=2)
    result = estimate_scale(proposal, (400,340), [frame]*8).scale_estimate
    if offset == 18:
        assert result.width_m is None
    else:
        assert result.lanes == 2
        assert result.width_range[0] < 3.35*200/95 < result.width_range[1]
    assert result.length_range[0] < 36 < result.length_range[1]
