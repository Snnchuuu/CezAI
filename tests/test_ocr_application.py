import sys

import pytest
from openpyxl import load_workbook

from cezai.ui.archive import ArchiveService
from cezai.ui.reporting import ReportService
from src.database.models import VehicleORM, ViolationORM


@pytest.mark.parametrize("confirmed", [True, False])
def test_plate_at_violation_is_preserved_in_archive_and_exports(real_analysis_fixture, tmp_path, confirmed):
    f = real_analysis_fixture
    f.confirmed = confirmed
    run = f.service.prepare(f.owner, str(f.path), f.calibration)
    frames = list(run.run(should_stop=lambda: False))
    assert frames[-1].vehicles[0].license_plate == "06 ABC 123"
    archive = ArchiveService(f.auth)
    rows = archive.query(f.owner)
    assert len(rows) == 2
    row = next(r for r in rows if r.track_id == 1)
    assert row.license_plate == ("06 ABC 123" if confirmed else None)
    assert len(archive.query(f.owner, "06 ABC 123")) == int(confirmed)

    reports = ReportService(f.auth, run.evidence)
    reports.export(f.owner, "pdf", tmp_path / "notice.pdf", record_id=row.record_id)
    reports.export(f.owner, "xlsx", tmp_path / "archive.xlsx")
    workbook = load_workbook(tmp_path / "archive.xlsx")
    assert any("06 ABC 123" in str(cell.value)
               for sheet in workbook for cells in sheet for cell in cells) == confirmed
    with f.sessions() as db:
        assert db.query(ViolationORM).count() == db.query(VehicleORM).count() == 2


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
