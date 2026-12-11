from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, get_ident
import re
import time
import zlib
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook
from PyQt6.QtCore import QDateTime
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QFileDialog, QMessageBox
from src.database.models import VehicleORM, ViolationORM
from src.reports.excel_exporter import ExcelExporter
from cezai.ui.analysis import EvidenceStore
from cezai.ui.auth import UserIdentity
from cezai.ui.reporting import ReportService, ReportCancelled
from cezai.ui.report_view import ReportView
from cezai.ui.main_window import MainWindow


@pytest.fixture
def reports(management_db, tmp_path):
    auth, admin, sessions, owner = management_db
    root = tmp_path / "evidence"
    root.mkdir()
    import numpy as np
    import cv2
    cv2.imwrite(str(root / "sample.jpg"), np.full((180, 320, 3), (180, 50, 20), dtype=np.uint8))
    when = datetime(2026, 12, 10, 12, 34, 56)
    with sessions() as session:
        for i, plate in enumerate(("06 ÇĞİÖŞÜ 123", None, "=HYPERLINK(1)")):
            vehicle = VehicleORM(track_id=i, vehicle_type="Otomobil", plate_number=plate)
            session.add(vehicle)
            session.flush()
            session.add(ViolationORM(vehicle_id=vehicle.id, speed=131.25, speed_limit=100,
                fine_amount=3135.5, penalty_points=15, timestamp=when + timedelta(days=i),
                evidence_image_path="sample.jpg" if i == 0 else "missing.jpg"))
        session.commit()
    return SimpleNamespace(service=ReportService(auth, EvidenceStore(root)), auth=auth, admin=admin,
                           sessions=sessions, owner=owner, when=when, root=root)


def wait_for(predicate):
    deadline = time.monotonic() + 8
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail("report thread timed out")
        QTest.qWait(5)


def pdf_text(path):
    # Decode the actual fpdf2 Unicode subset maps/content streams without an extra PDF dependency.
    streams = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", path.read_bytes(), re.S):
        content = match.group(1)
        try:
            content = zlib.decompress(content)
        except zlib.error:
            pass
        streams.append(content)
    maps = []
    for content in streams:
        if b"beginbfchar" in content:
            mapping = {}
            for section in re.findall(rb"beginbfchar(.*?)endbfchar", content, re.S):
                for code, value in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", section):
                    mapping[int(code, 16)] = bytes.fromhex(value.decode()).decode("utf-16-be")
            maps.append(mapping)
    text = []
    for content in streams:
        for value in re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", content, re.S):
            value = re.sub(rb"\\([0-7]{1,3}|.)", lambda m: bytes([int(m[1], 8)]) if m[1][:1].isdigit()
                           else {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(m[1], m[1]), value)
            if len(value) % 2 == 0:
                codes = [int.from_bytes(value[i:i+2], "big") for i in range(0, len(value), 2)]
                # Both regular and bold subsets are tried; assert exact expected phrases below.
                text.extend("".join(mapping.get(code, "?") for code in codes) for mapping in maps)
    return "\n".join(text)


def test_real_pdf_unicode_information_and_image(reports, tmp_path):
    path = tmp_path / "report.pdf"
    output = reports.service.export(reports.owner, "pdf", path, record_id=1)
    assert output.count == 1 and output.total == 3135.5 and not output.warning
    data = path.read_bytes()
    assert data.startswith(b"%PDF-") and b"/Subtype /Image" in data
    text = pdf_text(path)
    for value in ("06 ÇĞİÖŞÜ 123", "Otomobil", "10.12.2026 12:34", "131,25 km/sa", "100,00 km/sa",
                  "3.135,50 TL", "15 Puan", "Eğitim amaçlı radar simülasyonu", "Resmî trafik cezası belgesi değildir."):
        assert value in text
    with reports.sessions() as session:
        assert session.get(ViolationORM, 1).evidence_image_path == "sample.jpg"


def test_pdf_missing_evidence_unread_plate_and_unsafe_path(reports, tmp_path):
    for unsafe in ("missing.jpg", "../outside.jpg"):
        with reports.sessions() as session:
            session.get(ViolationORM, 2).evidence_image_path = unsafe
            session.commit()
        path = tmp_path / "missing.pdf"
        result = reports.service.export(reports.owner, "pdf", path, record_id=2, overwrite=path.exists())
        assert result.warning
        text = pdf_text(path)
        assert "Okunamadı" in text and "kanıt fotoğrafı bulunmamaktadır" in text
        assert b"/Subtype /Image" not in path.read_bytes()


def test_excel_real_numbers_unicode_formula_and_empty_output(reports, tmp_path):
    path = tmp_path / "report.xlsx"
    result = reports.service.export(reports.owner, "xlsx", path)
    assert result.count == 3 and result.total == 9406.5
    wb = load_workbook(path)
    try:
        ws = wb["Hız İhlalleri"]
        assert ws.max_row == 4 and ws.max_column == 8
        assert ws["B2"].value == "=HYPERLINK(1)" and ws["B2"].data_type == "s"
        assert ws["B3"].value == "Okunamadı" and ws["B4"].value == "06 ÇĞİÖŞÜ 123"
        assert ws["D2"].value == 131.25 and ws["F2"].value == 3135.5
        assert all(ws.cell(2,c).data_type == "n" for c in (1,4,5,6,7))
        assert "Resmî" in wb["Bilgilendirme"]["A1"].value
    finally:
        wb.close()
    empty = tmp_path / "empty.xlsx"
    assert reports.service.export(reports.owner, "xlsx", empty, plate="NO MATCH").count == 0
    wb = load_workbook(empty)
    assert wb.worksheets[0].max_row == 1
    wb.close()


@pytest.mark.parametrize("text", ["=1+2", "+SUM(A1)", "-1+2", "@SUM(A1)", "\t=1+2", "#REF!"])
def test_excel_text_is_never_formula(tmp_path, text):
    record = SimpleNamespace(id=1, vehicle=SimpleNamespace(plate_number=text, vehicle_type=text),
        speed=120, speed_limit=100, fine_amount=1506, penalty_points=10, timestamp=None)
    path = tmp_path / "literal.xlsx"
    ExcelExporter().export_violations([record], str(path))
    wb = load_workbook(path, data_only=False)
    assert wb.worksheets[0]["B2"].value == text and wb.worksheets[0]["B2"].data_type == "s"
    assert wb.worksheets[0]["C2"].data_type == "s"
    wb.close()


def test_filters_and_more_than_500_are_complete(reports, tmp_path):
    assert len(reports.service.query(reports.owner, "ÇĞİ", reports.when, reports.when)) == 1
    with reports.sessions() as session:
        session.add_all([ViolationORM(vehicle_id=1, speed=120, speed_limit=100, fine_amount=1,
                         penalty_points=1, timestamp=reports.when) for _ in range(501)])
        session.commit()
    assert len(reports.service.query(reports.owner)) == 504
    path = tmp_path / "all.xlsx"
    assert reports.service.export(reports.owner, "xlsx", path, plate="ÇĞİ").count == 502
    wb = load_workbook(path, read_only=True)
    assert wb.worksheets[0].max_row == 503
    wb.close()
    with pytest.raises(ValueError):
        reports.service.query(reports.owner, start=reports.when, end=reports.when-timedelta(days=1))


def test_auth_and_operator_access(reports, tmp_path):
    for identity in (None, UserIdentity(reports.owner.user_id, 'retired', 'operator')):
        with pytest.raises(PermissionError):
            reports.service.export(identity, 'xlsx', tmp_path/'denied.xlsx')
    assert not (tmp_path/'denied.xlsx').exists()


def test_write_error_preserves_target_and_cleans_temp(reports, tmp_path, monkeypatch):
    target = tmp_path/"existing.xlsx"
    target.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        reports.service.export(reports.owner,"xlsx",target)
    def broken(self, records, path):
        Path(path).write_bytes(b"partial")
        raise OSError("disk failure")
    monkeypatch.setattr(ExcelExporter,"export_violations",broken)
    with pytest.raises(OSError, match="disk failure"):
        reports.service.export(reports.owner,"xlsx",target,overwrite=True)
    assert target.read_bytes() == b"original"
    assert not list(tmp_path.glob(".cezai-report-*"))


def test_cancel_after_generation_does_not_publish(reports, tmp_path, monkeypatch):
    cancelled = Event()
    original = ExcelExporter.export_violations
    def generate(self, records, path):
        result = original(self,records,path)
        cancelled.set()
        return result
    monkeypatch.setattr(ExcelExporter,"export_violations",generate)
    with pytest.raises(ReportCancelled):
        reports.service.export(reports.owner,"xlsx",tmp_path/"cancel.xlsx",should_stop=cancelled.is_set)
    assert not (tmp_path/"cancel.xlsx").exists() and not list(tmp_path.glob(".cezai-report-*"))


def test_report_view_filters_cancel_dialog_overwrite_and_error(reports,tmp_path,monkeypatch):
    view=ReportView(reports.service,lambda:reports.owner)
    try:
        view.reload();wait_for(lambda:not view.busy)
        assert view.reportTable.rowCount()==3 and "9.406,50" in view.summaryLabel.text()
        view.reportTable.selectRow(0)
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:("",""))
        view.export("pdf");assert not view.busy
        path=tmp_path/"selected.pdf"
        path.write_bytes(b"original")
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(path),""))
        monkeypatch.setattr(QMessageBox,"question",lambda *a:QMessageBox.StandardButton.No)
        view.export("pdf");assert path.read_bytes()==b"original" and not view.busy
        monkeypatch.setattr(QMessageBox,"question",lambda *a:QMessageBox.StandardButton.Yes)
        view.export("pdf");wait_for(lambda:not view.busy)
        assert path.read_bytes().startswith(b"%PDF-") and "aktarıldı" in view.reportStatus.text()
        view.plateFilter.setText("ÇĞİ");view.dateFilter.setChecked(True)
        view.startDate.setDateTime(QDateTime(reports.when));view.endDate.setDateTime(QDateTime(reports.when))
        view.reload();wait_for(lambda:not view.busy)
        assert view.reportTable.rowCount()==1
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(tmp_path/"missing"/"bad.xlsx"),""))
        view.export("xlsx");wait_for(lambda:not view.busy)
        assert "başarısız" in view.reportStatus.text() and view.searchButton.isEnabled()
    finally:
        view.shutdown();view.close()


@pytest.mark.parametrize("action", ["logout", "close"])
def test_window_waits_for_report_and_worker_owns_session(reports,tmp_path,monkeypatch,action):
    entered,release=Event(),Event()
    main_thread=get_ident()
    original=ExcelExporter.export_violations
    seen=[]
    def slow(self,records,path):
        seen.append(get_ident())
        assert records[0].vehicle.plate_number
        entered.set()
        assert release.wait(5)
        return original(self,records,path)
    monkeypatch.setattr(ExcelExporter,"export_violations",slow)
    window=MainWindow(identity=reports.owner,auth_service=reports.auth)
    window.report_view.service=reports.service
    window.show()
    target=tmp_path/"closing.xlsx"
    try:
        window.reportsNav.click();wait_for(lambda:not window.report_view.busy)
        assert window.pages.currentWidget() is window.report_view
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(target),""))
        window.report_view.export("xlsx");wait_for(entered.is_set)
        getattr(window,action)()
        assert window.report_view.busy and window.isVisible()
        release.set();wait_for(lambda:not window.report_view.busy)
        wait_for(lambda:not window.isVisible())
        assert seen==[seen[0]] and seen[0]!=main_thread
        assert not target.exists() and not list(tmp_path.glob(".cezai-report-*"))
        with reports.sessions() as session:
            assert session.query(ViolationORM).count()==3
    finally:
        release.set();window.report_view.shutdown();window.close()


def test_font_override_and_missing_font_are_explicit(reports, tmp_path, monkeypatch):
    import shutil
    from src.reports.pdf_generator import ViolationPdfGenerator
    regular, _ = ViolationPdfGenerator()._font_paths()
    portable = tmp_path / "portable.ttf"
    shutil.copyfile(regular, portable)
    monkeypatch.setenv("CEZAI_REPORT_FONT", str(portable))
    path = tmp_path / "portable.pdf"
    reports.service.export(reports.owner, "pdf", path, record_id=1)
    assert "06 ÇĞİÖŞÜ 123" in pdf_text(path)
    monkeypatch.setenv("CEZAI_REPORT_FONT", str(tmp_path / "absent.ttf"))
    with pytest.raises(ValueError, match="Unicode TTF"):
        reports.service.export(reports.owner, "pdf", tmp_path / "absent.pdf", record_id=1)
    assert not list(tmp_path.glob(".cezai-report-*"))


def test_revoked_session_cannot_publish_and_sessions_are_closed(reports, tmp_path, monkeypatch):
    original = ExcelExporter.export_violations
    def revoke(self, records, path):
        result = original(self, records, path)
        reports.auth.revoke(reports.owner)
        return result
    monkeypatch.setattr(ExcelExporter, "export_violations", revoke)
    with pytest.raises(PermissionError):
        reports.service.export(reports.owner, "xlsx", tmp_path / "revoked.xlsx")
    assert not (tmp_path / "revoked.xlsx").exists()
    assert not list(tmp_path.glob(".cezai-report-*"))
    assert reports.sessions.kw["bind"].pool.checkedout() == 0


def test_unconfirmed_file_race_does_not_overwrite(reports, tmp_path, monkeypatch):
    original = ExcelExporter.export_violations
    target = tmp_path / "race.xlsx"
    def race(self, records, path):
        result = original(self, records, path)
        target.write_bytes(b"another file")
        return result
    monkeypatch.setattr(ExcelExporter, "export_violations", race)
    with pytest.raises(FileExistsError):
        reports.service.export(reports.owner, "xlsx", target)
    assert target.read_bytes() == b"another file"
    assert not list(tmp_path.glob(".cezai-report-*"))


def test_ui_extension_and_empty_results(reports, tmp_path, monkeypatch):
    view = ReportView(reports.service, lambda: reports.owner)
    try:
        view.reload(); wait_for(lambda: not view.busy)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "no-extension"), ""))
        view.export("xlsx"); wait_for(lambda: not view.busy)
        assert (tmp_path / "no-extension.xlsx").is_file()
        view.plateFilter.setText("NO MATCH")
        assert not view.excelButton.isEnabled()  # stale summary cannot be exported as a new filter
        view.reload(); wait_for(lambda: not view.busy)
        assert view.reportTable.rowCount() == 0 and "0 kayıt" in view.summaryLabel.text()
        assert not view.pdfButton.isEnabled() and not view.excelButton.isEnabled()
    finally:
        view.shutdown(); view.close()


def test_nonexistent_record_closes_session_and_removes_temp(reports, tmp_path):
    with pytest.raises(ValueError, match="bulunamıyor"):
        reports.service.export(reports.owner, "pdf", tmp_path / "absent.pdf", record_id=999)
    assert reports.sessions.kw["bind"].pool.checkedout() == 0
    assert not list(tmp_path.glob(".cezai-report-*"))
