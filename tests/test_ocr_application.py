import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from openpyxl import load_workbook

from cezai.ui.ocr_config import OCRConfiguration
from cezai.ui.plate_review import PlateReviewService
from cezai.ui.archive import ArchiveService
from cezai.ui.reporting import ReportService
from src.database.models import VehicleORM, ViolationORM


@pytest.fixture
def pilot(real_analysis_fixture, tmp_path):
    f = real_analysis_fixture
    model = tmp_path / 'latin'
    model.mkdir()
    for name in ('inference.yml', 'inference.json', 'inference.pdiparams'):
        (model / name).write_text('placeholder for injected reader')
    f.ocr = OCRConfiguration('paddle-pilot', sys.executable, str(model))
    return f


def run_pilot(f):
    run = f.service.prepare(f.owner, str(f.path), f.calibration, ocr_configuration=f.ocr)
    return run, list(run.run(should_stop=lambda: False))


@pytest.mark.parametrize('late', [False, True])
def test_pilot_candidate_is_not_plate_until_manual_review_and_exports(pilot, late, tmp_path):
    f = pilot
    f.confirmed = not late
    run, frames = run_pilot(f)
    assert run.pipeline.manual_plate_review
    assert all(v.license_plate is None for frame in frames for v in frame.vehicles)
    assert frames[-1].vehicles[0].plate_candidate == '06 ABC 123'
    assert all(e.license_plate is None for frame in frames for e in frame.violations)
    archive = ArchiveService(f.auth)
    rows = archive.query(f.owner)
    assert len(rows) == 2
    assert all(r.plate_review_status == 'manual_pending' and r.license_plate is None for r in rows)
    reports = ReportService(f.auth, run.evidence)
    row = next(r for r in rows if r.track_id == 1)
    with pytest.raises(ValueError, match='manuel'):
        reports.export(f.owner, 'pdf', tmp_path / 'pending.pdf', record_id=row.record_id)
    with pytest.raises(ValueError, match='manuel'):
        reports.export(f.owner, 'xlsx', tmp_path / 'pending.xlsx')
    reviewer = PlateReviewService(f.auth)
    with pytest.raises(ValueError):
        reviewer.approve(f.owner, row.record_id, row.plate_candidate)
    assert reviewer.approve(f.owner, row.record_id, row.plate_candidate, evidence_checked=True)
    with pytest.raises(ValueError):
        reviewer.approve(f.owner, row.record_id, row.plate_candidate, evidence_checked=True)
    after = archive.query(f.owner, '06 ABC 123')
    assert len(after) == 1 and after[0].plate_review_status == 'manual_verified'
    assert (after[0].speed, after[0].fine_amount, after[0].timestamp, after[0].evidence_path) == (
        row.speed, row.fine_amount, row.timestamp, row.evidence_path)
    reports.export(f.owner, 'pdf', tmp_path / 'approved.pdf', record_id=row.record_id)
    reports.export(f.owner, 'xlsx', tmp_path / 'approved.xlsx', plate='06 ABC 123')
    workbook = load_workbook(tmp_path / 'approved.xlsx')
    assert any('06 ABC 123' in str(cell.value) for sheet in workbook for cells in sheet for cell in cells)
    with f.sessions() as db:
        assert db.query(ViolationORM).count() == db.query(VehicleORM).count() == 2


def test_review_mismatch_and_revocation_cannot_link(pilot):
    f = pilot
    run_pilot(f)
    row = ArchiveService(f.auth).query(f.owner)[0]
    reviewer = PlateReviewService(f.auth)
    with pytest.raises(ValueError):
        reviewer.approve(f.owner, row.record_id, '51 DP 343', evidence_checked=True)
    f.auth.revoke(f.owner)
    with pytest.raises(PermissionError):
        reviewer.approve(f.owner, row.record_id, row.plate_candidate, evidence_checked=True)
    with f.sessions() as db:
        assert all(v.plate_number is None for v in db.query(VehicleORM))


def test_portable_configuration_never_changes_default(monkeypatch, tmp_path):
    path = tmp_path / 'ocr.json'
    path.write_text(json.dumps(dict(backend='paddle-pilot', worker_python='env/python.exe',
                                   model_directory='latin')))
    monkeypatch.setenv('CEZAI_OCR_CONFIG', str(path))
    config = OCRConfiguration.from_environment()
    assert config.backend == 'easy'
    assert config.worker_python == str(tmp_path / 'env/python.exe')
    assert config.model_directory == str(tmp_path / 'latin')


@pytest.mark.parametrize('contents', ['[]', '{"worker_python": 123}', '{broken'])
def test_invalid_configuration_is_rejected(monkeypatch, tmp_path, contents):
    path = tmp_path / 'invalid.json'
    path.write_text(contents)
    monkeypatch.setenv('CEZAI_OCR_CONFIG', str(path))
    with pytest.raises(ValueError):
        OCRConfiguration.from_environment()


def test_saved_paths_survive_normal_restart_without_engine_switch(monkeypatch, tmp_path):
    for key in ('CEZAI_OCR_CONFIG', 'CEZAI_OCR_PYTHON', 'CEZAI_OCR_MODEL', 'CEZAI_OCR_CACHE'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    model = tmp_path / 'model'
    model.mkdir()
    for name in ('inference.yml', 'inference.json', 'inference.pdiparams'):
        (model / name).write_text('injected model')
    selected = OCRConfiguration('paddle-pilot', sys.executable, str(model))
    selected.save_paths()
    saved = json.loads(selected.config_path().read_text())
    assert 'backend' not in saved
    reloaded = OCRConfiguration.from_environment()
    assert reloaded.backend == 'easy'
    assert reloaded.worker_python == str(Path(sys.executable).resolve())
    assert reloaded.model_directory == str(model)
    OCRConfiguration('paddle-pilot', reloaded.worker_python, reloaded.model_directory).validate()
    from cezai.ui.radar_view import RadarView
    view = RadarView()
    try:
        assert view.ocrPython.text() == reloaded.worker_python
        assert view.ocrModel.text() == reloaded.model_directory
    finally:
        view.close()


def test_invalid_save_keeps_existing_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv('CEZAI_OCR_CONFIG', str(tmp_path / 'ocr.json'))
    OCRConfiguration().save_paths()
    before = (tmp_path / 'ocr.json').read_bytes()
    with pytest.raises(ValueError):
        OCRConfiguration('paddle-pilot', str(tmp_path / 'missing.exe'), str(tmp_path)).save_paths()
    assert (tmp_path / 'ocr.json').read_bytes() == before


def test_cancelled_path_dialog_restores_current_paths(monkeypatch):
    from cezai.ui.radar_view import RadarView
    from PyQt6.QtWidgets import QDialog
    view = RadarView()
    original = view.ocrPython.text()
    def cancel():
        view.ocrPython.setText('discarded-edit')
        return QDialog.DialogCode.Rejected
    monkeypatch.setattr(view.ocrPathsDialog, 'exec', cancel)
    try:
        view._open_ocr_paths()
        assert view.ocrPython.text() == original
    finally:
        view.close()


def test_standard_entrypoint_database_can_be_isolated(tmp_path):
    import subprocess
    import os
    environment = os.environ.copy()
    url = 'sqlite:///' + str(tmp_path / 'only-test.db')
    environment['CEZAI_DATABASE_URL'] = url
    result = subprocess.run([sys.executable, '-B', '-c',
        'from src.database.connection import DATABASE_URL; print(DATABASE_URL)'],
        env=environment, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == url


def test_radar_selection_and_locking(real_analysis_fixture):
    from cezai.ui.main_window import MainWindow
    f = real_analysis_fixture
    window = MainWindow(identity=f.owner, auth_service=f.auth, real_analysis_service=f.service)
    try:
        assert window.radar.ocr_configuration().backend == 'easy'
        window.radar.modeCombo.setCurrentIndex(1)
        window.radar.ocrCombo.setCurrentIndex(1)
        assert window.radar.ocr_configuration().manual_review
        window._set_state('running', 'test')
        assert not window.radar.ocrCombo.isEnabled()
        assert not window.radar.ocrPathsButton.isEnabled()
        assert window.radar.onlyROI.isEnabled() and window.radar.showROI.isEnabled()
        window._set_state('idle', 'test')
        assert window.radar.ocrForm.isEnabled()
        assert window.radar.ocrCombo.isEnabled() and window.radar.ocrPathsButton.isEnabled()
    finally:
        window.close()


@pytest.mark.parametrize('failure', ['reader-construction', 'database-authorization', None])
def test_pilot_preparation_owns_backend_and_keeps_profile_bounded(pilot, monkeypatch, failure):
    import cezai.ui.analysis as module
    from cezai.vision.plate_reader import PlateReader
    f = pilot
    backend = Mock()
    factory = Mock(return_value=backend)
    monkeypatch.setattr(module, 'PaddleOCRStrategy', factory)
    calls = []
    class Reader(PlateReader):
        def __init__(self, **kwargs):
            calls.append(kwargs)
            if failure == 'reader-construction':
                raise RuntimeError('model init failure')
            self.ocr_strategy = kwargs['ocr_strategy']
    monkeypatch.setattr(module, 'PlateReader', Reader)
    f.service.plate_reader_factory = None
    f.resources.plate_weights = Path('injected-plate.pt')
    f.resources.ocr_directory = Path(f.ocr.model_directory)
    if failure == 'database-authorization':
        monkeypatch.setattr(f.service, '_authorize_write', Mock(side_effect=PermissionError('revoked')))
    if failure:
        with pytest.raises((RuntimeError, PermissionError)):
            f.service.prepare(f.owner, str(f.path), f.calibration, ocr_configuration=f.ocr)
        backend.close.assert_called_once()
    else:
        run = f.service.prepare(f.owner, str(f.path), f.calibration, ocr_configuration=f.ocr)
        assert run.pipeline.manual_plate_review and run.pipeline.late_plate_linker
        run.close()
        backend.close.assert_called_once()
    assert calls[0]['small_plate_reads_per_track'] == 0
    assert calls[0]['departing_confirmation'] is True
    assert factory.call_args.kwargs['preprocessing'] == 'raw'
