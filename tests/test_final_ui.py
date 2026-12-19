"""Final UI regression: geometry, Turkish inputs, secure viewer and owner lifecycle."""
from dataclasses import replace
from datetime import datetime
from threading import Event
from types import SimpleNamespace
import secrets

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest

from cezai.core.pipeline import FrameResult
from cezai.ui.analysis import EvidenceStore
from cezai.ui.archive import ArchiveService
from cezai.ui.archive_view import ArchiveView
from cezai.ui.auth import UserIdentity
from cezai.ui.calibration import image_rect
from cezai.ui.calibration_view import CalibrationView
from cezai.ui.icons import navigation_icon
from cezai.ui.main_window import MainWindow
from cezai.ui.theme import STYLESHEET
from src.database.models import VehicleORM, ViolationORM
from test_workers import FakePipeline, wait_for


def events():
    QTest.qWait(5)


@pytest.mark.parametrize("size",[(1100,760),(1400,920),(1920,1080)])
def test_radar_aspect_layout_and_resize_roundtrip(size):
    window=MainWindow(identity=UserIdentity(1,"ui_admin","admin"))
    try:
        window.resize(*size);window.show();events()
        frame=np.zeros((1080,1920,3),np.uint8)
        window.radar.show_frame(FrameResult(25,1,frame,(),(),25,26,2));events()
        for current in [size,(1920,1080),(1100,760),size]:
            window.resize(*current);events();window.radar._scale_image();events()
            radar=window.radar;label=radar.videoLabel;pix=label.pixmap()
            assert (window.width(),window.height())==current
            assert abs(pix.width()/pix.height()-16/9)<.015
            assert pix.width()<=label.width() and pix.height()<=label.height()
            pos=label.mapTo(radar.videoShell,QPoint(0,0))
            assert pos.y()+label.height()<=radar.videoShell.height()
            assert pos.x()+label.width()<=radar.videoShell.width()
            assert radar._wide_layout==(current[0]==1920)
            assert radar.vehicleTable.columnWidth(2)>=100
            assert radar.vehicleTable.height()>=120
        assert not window.radar.startButton.isEnabled() and window.radar.selectButton.isEnabled()
        assert not window.radar.stopButton.isEnabled()
        assert "Kaynak video FPS" in window.radar.previewMeta.text()
        assert window.radar.violationsTitle.text()=="Son ihlaller"
    finally:
        window.close()


def test_calibration_turkish_numbers_steps_and_validation(tmp_path):
    view=CalibrationView(lambda:True)
    try:
        path=str(tmp_path/"synthetic.mp4")
        view.set_video(path);view.set_frame(path,np.zeros((100,200,3),np.uint8));view.show();events()
        for spin,text,expected in [(view.widthInput,"7",7),(view.lengthInput,"50",50),
                                   (view.widthInput,"7,25",7.25)]:
            spin.lineEdit().setFocus();spin.lineEdit().selectAll();QTest.keyClicks(spin.lineEdit(),text)
            QTest.keyClick(spin.lineEdit(),Qt.Key.Key_Return)
            assert spin.value()==expected and spin.decimals()==4
        assert view.widthInput.text()=="7,2500" and view.lengthInput.text()=="50,0000"
        view.widthInput.stepUp();assert view.widthInput.value()==8.25
        view.widthInput.stepDown();assert view.widthInput.value()==7.25
        for point in [(10,10),(190,10),(190,90),(10,90)]:view.add_point(*point)
        view.apply()
        assert view.data.target_width_m==7.25 and view.data.target_length_m==50
        assert "entegrasyonu" not in view.calibrationStatus.text()
        assert "Fiziksel yol ölçülerini" in view.instructionsLabel.text()
        assert "tahmini simülasyon" in view.instructionsLabel.text()
        view.widthInput.setValue(0);view.apply()
        assert view.data is None and "geçersiz" in view.calibrationStatus.text()
    finally:
        view.close()


def test_calibration_points_remain_in_original_pixels_after_resize(tmp_path):
    view=CalibrationView(lambda:True)
    try:
        path=str(tmp_path/"synthetic.mp4");view.set_video(path)
        view.set_frame(path,np.zeros((2160,3840,3),np.uint8));view.resize(1100,760);view.show();events()
        view.add_point(1000,800);before=view.canvas.points
        for size in [(1920,1080),(1100,760),(1400,920)]:
            view.resize(*size);events()
            assert view.canvas.points==before
            assert (view.canvas.image.width(),view.canvas.image.height())==(3840,2160)
        left,top,width,height=image_rect(view.canvas.width(),view.canvas.height(),3840,2160)
        x,y=2000,1500
        QTest.mouseClick(view.canvas,Qt.MouseButton.LeftButton,pos=QPoint(round(left+x*width/3840),round(top+y*height/2160)))
        assert view.canvas.points[1]==pytest.approx((x,y),abs=6)
    finally:
        view.close()


@pytest.fixture
def evidence_ui(management_db,tmp_path):
    auth,admin,sessions,owner=management_db
    root=tmp_path/"evidence";root.mkdir()
    path=root/"sample.png"
    image=QImage(1600,900,QImage.Format.Format_RGB888);image.fill(QColor("#23415c"));assert image.save(str(path))
    with sessions() as db:
        vehicle=VehicleORM(track_id=59,vehicle_type="truck");db.add(vehicle);db.flush()
        db.add(ViolationORM(vehicle_id=vehicle.id,speed=118.38,speed_limit=90,fine_amount=3135,
                           penalty_points=15,timestamp=datetime.now(),evidence_image_path="sample.png"));db.commit()
    return SimpleNamespace(auth=auth,admin=admin,sessions=sessions,owner=owner,root=root,path=path)


def archive(fixture):
    view=ArchiveView(ArchiveService(fixture.auth),lambda:fixture.owner,EvidenceStore(fixture.root))
    view.setStyleSheet(STYLESHEET);view.resize(1100,760);view.show();view.reload()
    wait_for(lambda:not view.busy);view.archiveTable.selectRow(0);events()
    return view


def test_evidence_double_click_large_aspect_and_clear_closes_viewer(evidence_ui):
    view=archive(evidence_ui)
    try:
        assert view.enlargeButton.isEnabled() and view.evidenceLabel.maximumHeight()>280
        QTest.mouseDClick(view.evidenceLabel,Qt.MouseButton.LeftButton);events()
        dialog=view._evidence_dialog
        assert dialog is not None and dialog.isVisible()
        assert (dialog.image.width(),dialog.image.height())==(1600,900)
        for size in [(1200,800),(600,400),(1500,900)]:
            dialog.resize(*size);events()
            pix=dialog.imageLabel.pixmap()
            assert abs(pix.width()/pix.height()-16/9)<.015
            assert pix.width()<=dialog.imageLabel.width() and pix.height()<=dialog.imageLabel.height()
        closed=[];dialog.finished.connect(closed.append)
        view.clear();assert view._evidence_dialog is None and closed
        assert not view.enlargeButton.isEnabled()
    finally:
        view.shutdown();view.close()


@pytest.mark.parametrize("failure",["missing","unsafe"])
def test_large_viewer_rechecks_missing_and_unsafe_paths(evidence_ui,failure):
    view=archive(evidence_ui)
    try:
        view.open_evidence();assert view._evidence_dialog is not None
        if failure=="missing":
            evidence_ui.path.unlink()
        else:
            view._rows=(replace(view._rows[0],evidence_path="../outside.png"),)
        view.open_evidence()
        assert view._evidence_dialog is None and view._image is None
        assert not view.enlargeButton.isEnabled()
        assert ("bulunamadı" if failure=="missing" else "dışında") in view.evidenceLabel.text()
    finally:
        view.shutdown();view.close()


def test_large_viewer_revalidates_revoked_identity(evidence_ui):
    view=archive(evidence_ui)
    try:
        view.open_evidence();evidence_ui.auth.revoke(evidence_ui.owner);view.open_evidence()
        assert view._evidence_dialog is None and view.archiveTable.rowCount()==0
        assert "Oturum" in view.archiveStatus.text()
    finally:
        view.shutdown();view.close()


@pytest.mark.parametrize("role",["admin","operator"])
def test_role_icons_badges_and_management_guards(management_db,role):
    auth,admin,_,owner=management_db
    if role=="operator":
        identity=UserIdentity(owner.user_id,"retired_operator","operator")
    else:identity=owner
    window=MainWindow(identity=identity,auth_service=auth)
    try:
        assert window.sessionInfo.property("userRole")==role
        assert ("Yönetici" if role=="admin" else "Operatör") in window.sessionInfo.text()
        for button in [window.radarNav,window.calibrationNav,window.archiveNav,window.reportsNav,window.adminNav,window.logoutButton]:
            assert not button.icon().isNull()
        assert window.adminNav.isEnabled()==(role=="admin")
        assert "Yalnızca yönetici" in window.adminNav.toolTip()
        assert window.adminNav.icon().cacheKey()==navigation_icon("settings" if role=="admin" else "lock").cacheKey()
        if role=="operator":
            before=window.pages.currentWidget();window._navigate("Yönetim")
            assert window.pages.currentWidget() is before
            with pytest.raises(PermissionError):admin.list_users(identity)
        assert "simülasyon" in window.sidebarNote.text()
        assert "geliştirme" not in window.sidebarNote.text().lower()
    finally:
        window.close()


@pytest.mark.parametrize("action",["logout","close"])
def test_owner_exit_closes_large_evidence_and_joins_worker(evidence_ui,action):
    fixture=evidence_ui;pipeline=FakePipeline(count=30,block=Event())
    window=MainWindow(identity=fixture.owner,auth_service=fixture.auth,analysis_factory=lambda path: pipeline,
                      real_analysis_service=SimpleNamespace(evidence_root=fixture.root))
    window._video_path = "test.mp4"
    window.calibration_data = object()
    window.show()
    try:
        window.archive_view.reload();wait_for(lambda:not window.archive_view.busy)
        window.archive_view.archiveTable.selectRow(0);window.archive_view.open_evidence()
        assert window.archive_view._evidence_dialog is not None
        window.start_processing();wait_for(pipeline.entered.is_set)
        getattr(window,action)()
        assert window.archive_view._evidence_dialog is None
        wait_for(lambda:not window.session.is_running);wait_for(lambda:not window.isVisible())
        assert pipeline.closed.is_set()
    finally:
        window.session.shutdown();window.archive_view.shutdown();window.close()
