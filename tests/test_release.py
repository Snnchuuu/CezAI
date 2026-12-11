"""Final release contracts: admin-only, current status, presentation and safe deletion."""
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
from openpyxl import load_workbook

from cezai.ui.auth import AuthService, AuthenticationError, AuthStorageError, UserIdentity
from cezai.ui.demo_account import DEMO_USERNAME, DEMO_PASSWORD_HASH
from cezai.ui.analysis import EvidenceStore
from cezai.ui.archive import ArchiveService
from cezai.ui import activity
from cezai.ui.vehicle_status import vehicle_status
from cezai.ui.radar_view import RadarView
from cezai.core.pipeline import VehicleObservation, FrameResult
from cezai.vision.speed_estimator import SpeedMeasurement
from cezai.penalty.strategies import HighwayPenaltyStrategy
from cezai.penalty.policy import PenaltyPolicy, PenaltyTier
from src.database.connection import init_db
from src.database.models import UserORM, VideoORM, VehicleORM, ViolationORM, SystemSettingsORM
from src.database.repository import SettingsRepository, UserRepository
from src.reports.excel_exporter import ExcelExporter


def test_shared_bootstrap_idempotent_and_never_overwrites_existing(tmp_path):
    engine = create_engine('sqlite:///'+str(tmp_path/'empty.db'))
    sessions = sessionmaker(bind=engine)
    auth = AuthService(sessions, lambda: init_db(engine)); auth.initialize()
    assert auth.ensure_demo_admin() is True
    assert auth.ensure_demo_admin() is False
    with sessions() as db:
        user = db.query(UserORM).one()
        assert (user.username, user.role, user.password_hash) == (DEMO_USERNAME, 'admin', DEMO_PASSWORD_HASH)
        user.password_hash = 'existing-verifier'; db.commit()
    assert auth.ensure_demo_admin() is False
    with sessions() as db:
        assert db.query(UserORM).one().password_hash == 'existing-verifier'
    engine.dispose()


def test_retired_operator_cannot_login_or_authorize(management_db):
    auth, _, sessions, _ = management_db
    with sessions() as db:
        UserRepository(db).create_user('retired', 'Retired-test-password!', 'operator')
    with pytest.raises(AuthenticationError): auth.authenticate('retired', 'Retired-test-password!')
    assert not UserIdentity(1, 'retired', 'operator').can('radar')


@pytest.mark.parametrize('speed,inside,current,valid,color', [
    (85, False, True, True, '#9CA3AF'), (None, True, False, False, '#EAB308'),
    (85, True, True, True, '#22C55E'), (95, True, True, True, '#F97316'),
    (99, True, True, True, '#EF4444'), (130, True, False, True, '#EAB308'),
    (130, True, True, False, '#EAB308')])
def test_five_status_colors_use_current_measurement_and_strategy(speed, inside, current, valid, color):
    strategy = HighwayPenaltyStrategy()
    obs = VehicleObservation(1, 'car', None, 90, SpeedMeasurement(speed,current,valid,'test'),
        inside_measurement_area=inside, penalizable=bool(speed and strategy.calculate_details(speed,90).is_penalizable))
    assert vehicle_status(obs)[0] == color
    assert vehicle_status(replace(obs, license_plate='51 DP 343'))[0] == color


def test_custom_strategy_threshold_not_ui_constant():
    strategy = HighwayPenaltyStrategy(PenaltyPolicy((PenaltyTier(25, 10, 1, True),)))
    for speed,color in [(99,'#F97316'),(112.5,'#EF4444')]:
        obs = VehicleObservation(1,'car',None,90,SpeedMeasurement(speed,True,True,'ok'),
            inside_measurement_area=True,penalizable=strategy.calculate_details(speed,90).is_penalizable)
        assert vehicle_status(obs)[0] == color


def test_roi_toggles_are_presentation_only_and_keep_source_pixels():
    frame=np.zeros((100,200,3),np.uint8)
    observation=VehicleObservation(1,'car',None,90,SpeedMeasurement(None,False,False,'outside_measurement_area'),
        inside_measurement_area=False, normalized_bbox=(.1,.1,.3,.3))
    result=FrameResult(1,.1,frame,(observation,),(),normalized_roi=((.2,.2),(.8,.2),(.8,.8),(.2,.8)))
    view=RadarView();view.show_frame(result)
    metrics=view.previewMeta.text()
    assert view.vehicleTable.rowCount()==1
    view.onlyROI.setChecked(True)
    assert view.vehicleTable.rowCount()==0 and len(result.vehicles)==1
    view.showROI.setChecked(False)
    assert np.count_nonzero(frame)==0
    assert view._preview_count==1
    assert view.previewMeta.text()==metrics
    view.close()


@pytest.fixture
def archive_release(management_db,tmp_path):
    auth, _, sessions, owner=management_db
    root=tmp_path/'evidence';root.mkdir()
    for name in ('shared.jpg','unique.jpg'): (root/name).write_bytes(b'image')
    outside=tmp_path/'outside.jpg';outside.write_bytes(b'protected')
    with sessions() as db:
        video=VideoORM(filename=str(tmp_path/'source.mp4'));db.add(video);db.flush()
        for n,path in enumerate(('shared.jpg','./shared.jpg','unique.jpg','../outside.jpg'),1):
            vehicle=VehicleORM(video_id=video.id,track_id=n,vehicle_type='car');db.add(vehicle);db.flush()
            db.add(ViolationORM(vehicle_id=vehicle.id,speed=99,speed_limit=90,fine_amount=1506,
                penalty_points=10,evidence_image_path=path))
        db.flush()
        for n in range(1,5): SettingsRepository(db).set_setting('ocr.review.record.'+str(n),'{}',commit=False)
        SettingsRepository(db).set_setting('ocr.pilot.video.'+str(video.id),'manual',commit=False)
        SettingsRepository(db).set_setting('keep.settings','preserved',commit=False)
        db.commit()
    return SimpleNamespace(auth=auth,sessions=sessions,owner=owner,root=root,outside=outside,
        service=ArchiveService(auth,EvidenceStore(root)))


def test_single_multiple_clear_archive_preserve_shared_evidence_settings_and_users(archive_release):
    f=archive_release
    assert f.service.delete(f.owner,[1],confirmed=True)['deleted']==1
    assert (f.root/'shared.jpg').exists()
    result=f.service.delete(f.owner,[2,3],confirmed=True)
    assert result['deleted']==2 and result['cleaned_files']==2
    result=f.service.delete(f.owner,all_records=True,confirmed=True)
    assert result['deleted']==1 and result['warnings']
    assert f.outside.read_bytes()==b'protected'
    with f.sessions() as db:
        assert db.query(ViolationORM).count()==db.query(VehicleORM).count()==db.query(VideoORM).count()==0
        assert db.query(UserORM).count()==1
        settings={x.setting_key:x.setting_value for x in db.query(SystemSettingsORM)}
        assert settings['keep.settings']=='preserved'
        assert not any(k.startswith('ocr.') for k in settings)
    assert f.service.delete(f.owner,all_records=True,confirmed=True)['deleted']==0


def test_delete_commit_failure_preserves_rows_files_and_metadata(archive_release,monkeypatch):
    f=archive_release
    def failure(db): raise SQLAlchemyError('commit failed')
    def factory():
        db=f.sessions();event.listen(db,'before_commit',failure);return db
    monkeypatch.setattr(f.auth,'_session_factory',factory)
    with pytest.raises(AuthStorageError):f.service.delete(f.owner,[3],confirmed=True)
    with f.sessions() as db:
        assert db.query(ViolationORM).count()==4
        assert SettingsRepository(db).get_setting('ocr.review.record.3')=='{}'
    assert (f.root/'unique.jpg').exists()


@pytest.mark.parametrize('mode',['analysis','report','maintenance'])
def test_delete_rejects_active_work(archive_release,monkeypatch,mode):
    from cezai.ui.workers import VideoSession
    if mode=='analysis':monkeypatch.setattr(VideoSession,'has_active_session',lambda:True)
    elif mode=='report':monkeypatch.setattr(activity,'reports',1)
    else:monkeypatch.setattr(activity,'maintenance',True)
    with pytest.raises(ValueError,match='Aktif'):archive_release.service.delete(archive_release.owner,[1],confirmed=True)


def test_delete_requires_confirmation_and_current_admin(archive_release):
    f=archive_release
    with pytest.raises(ValueError):f.service.delete(f.owner,[1])
    with pytest.raises(PermissionError):f.service.delete(UserIdentity(1,'retired','operator'),[1],confirmed=True)
    f.auth.revoke(f.owner)
    with pytest.raises(PermissionError):f.service.delete(f.owner,[1],confirmed=True)


def test_file_cleanup_failure_is_reported_after_committed_delete(archive_release,monkeypatch):
    f=archive_release;original=Path.unlink
    def fail(path,*args,**kwargs):
        if path.name=='unique.jpg':raise PermissionError('test file lock')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',fail)
    result=f.service.delete(f.owner,[3],confirmed=True)
    assert result['deleted']==1 and 'test file lock' in result['warnings'][0]
    assert (f.root/'unique.jpg').exists()
    with f.sessions() as db:assert db.get(ViolationORM,3) is None


def test_excel_final_formats_types_and_more_than_500_rows(tmp_path):
    record=SimpleNamespace(id=1,vehicle=SimpleNamespace(plate_number='=1+1',vehicle_type='car'),
        speed=99.123456,speed_limit=90.0,fine_amount=1506.5,penalty_points=10,timestamp=datetime(2026,12,11,12,0))
    path=tmp_path/'release.xlsx';ExcelExporter().export_violations([record]*501,str(path))
    wb=load_workbook(path);ws=wb.worksheets[0]
    assert ws.max_row==502 and ws.auto_filter.ref=='A1:H502' and ws.freeze_panes=='A2'
    assert ws['B2'].value=='=1+1' and ws['B2'].data_type=='s'
    assert ws['C2'].value=='Otomobil'
    assert ws['D2'].value==99.123456 and ws['D2'].number_format=='#,##0.00'
    assert ws['H2'].value==record.timestamp and ws['H2'].data_type=='d'
    assert ws['A1'].font.bold and ws.column_dimensions['D'].width>=20
    wb.close()


def test_archive_delete_confirmation_cancel_and_second_confirmation(archive_release,monkeypatch):
    from PyQt6.QtWidgets import QMessageBox, QInputDialog
    from cezai.ui.archive_view import ArchiveView
    f=archive_release;view=ArchiveView(f.service,lambda:f.owner,EvidenceStore(f.root))
    view._rows=f.service.query(f.owner)
    monkeypatch.setattr(QMessageBox,'question',lambda *a:QMessageBox.StandardButton.No)
    view.delete_records(True)
    assert len(f.service.query(f.owner))==4
    monkeypatch.setattr(QMessageBox,'question',lambda *a:QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QInputDialog,'getText',lambda *a:('wrong',True))
    view.delete_records(True)
    assert len(f.service.query(f.owner))==4
    view.close()


def test_maintenance_blocks_report_and_new_video_session():
    from cezai.ui.workers import VideoSession
    @activity.report_operation
    def report():return True
    with activity.archive_operation():
        with pytest.raises(ValueError):report()
        worker=VideoSession()
        with pytest.raises(RuntimeError):worker.start(lambda:None)
    assert activity.reports==0 and not activity.maintenance


def test_real_pipeline_status_uses_saved_policy_and_keeps_stale_yellow(real_analysis_fixture):
    f=real_analysis_fixture
    run=f.service.prepare(f.owner,str(f.path),f.calibration)
    rows=list(run.run(should_stop=lambda:False))
    assert rows[-1].vehicles[0].penalizable is True
    assert vehicle_status(rows[-1].vehicles[0])[0]=='#EF4444'
    assert rows[-1].normalized_roi and rows[-1].vehicles[0].normalized_bbox
    old=rows[-1].vehicles[0]
    assert vehicle_status(replace(old,measurement=SpeedMeasurement(115,False,False,'invalid')))[0]=='#EAB308'


def test_running_radar_keeps_visual_toggles_but_locks_ocr_profile(management_db):
    from cezai.ui.main_window import MainWindow
    auth,_,_,owner=management_db
    window=MainWindow(identity=owner,auth_service=auth)
    window.radar.modeCombo.setCurrentIndex(1)
    window._state='running';window._refresh_controls()
    assert window.radar.onlyROI.isEnabled() and window.radar.showROI.isEnabled()
    assert not window.radar.ocrCombo.isEnabled() and not window.radar.ocrPathsButton.isEnabled()
    window._state='idle';window.close()
