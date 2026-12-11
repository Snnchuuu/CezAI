"""Existing exporters, fresh sessions and atomic publication; no ORM crosses threads."""
from dataclasses import dataclass
from pathlib import Path
import os
import tempfile
import sys
from types import SimpleNamespace

from cezai.ui.archive import ArchiveService
from src.database.models import ViolationORM
from src.reports.pdf_generator import ViolationPdfGenerator
from src.reports.excel_exporter import ExcelExporter
from cezai.ui.plate_review import require_reviewed
from cezai.ui.activity import report_operation


class ReportCancelled(Exception):
    pass


@dataclass(frozen=True)
class ReportOutput:
    path: str
    count: int
    total: float
    warning: str = ""


class ReportService:
    def __init__(self, auth, evidence_store):
        self.auth, self.evidence_store = auth, evidence_store

    def query(self, identity, plate="", start=None, end=None):
        return ArchiveService(self.auth).query(identity, plate, start, end, limit=None, permission="reports")

    @report_operation
    def export(self, identity, kind, output_path, *, record_id=None, plate="", start=None,
               end=None, overwrite=False, should_stop=lambda: False):
        self.auth.validate_session(identity, "reports")
        if kind not in {"pdf", "xlsx"}:
            raise ValueError("Desteklenmeyen rapor türü.")
        target = Path(output_path).absolute()
        if target.suffix.lower() != "." + kind:
            raise ValueError("Çıktı uzantısı rapor türüyle eşleşmiyor.")
        if start is not None and end is not None and start > end:
            raise ValueError("Başlangıç tarihi bitiş tarihinden sonra olamaz.")
        if target.exists() and not overwrite:
            raise FileExistsError("Dosya mevcut; üzerine yazma onayı gerekli.")
        def checkpoint():
            if should_stop():
                raise ReportCancelled("Rapor işlemi durduruldu.")
            self.auth.validate_session(identity, "reports")
        checkpoint()
        temporary = None
        try:
            fd, name = tempfile.mkstemp(prefix=".cezai-report-", suffix="." + kind, dir=target.parent)
            os.close(fd)
            temporary = Path(name)
            warning = ""
            # Relationships are read and the original exporters run inside this worker-local session.
            with self.auth.session_scope() as session:
                self.auth.validate_in_session(session, identity, "reports")
                if kind == "pdf":
                    record = session.get(ViolationORM, record_id)
                    if record is None:
                        raise ValueError("Seçilen ihlal artık bulunamıyor.")
                    require_reviewed(session, [record])
                    evidence = None
                    if record.evidence_image_path:
                        try:
                            resolved = self.evidence_store.resolve(record.evidence_image_path)
                            if resolved.is_file():
                                evidence = str(resolved)
                        except (ValueError, OSError):
                            pass
                    if evidence is None:
                        warning = "Kanıt görüntüsü bulunamadı veya güvenli kanıt alanında değil; raporda eksik olarak belirtildi."
                    # A projection avoids changing the persisted relative evidence path.
                    projection = SimpleNamespace(**{field: getattr(record, field) for field in
                        ("id", "timestamp", "speed", "speed_limit", "fine_amount", "penalty_points", "vehicle")},
                        evidence_image_path=evidence)
                    ViolationPdfGenerator().genarete_notice(projection, str(temporary))
                    count, total = 1, float(record.fine_amount or 0)
                else:
                    from src.database.repository import SqlAlchemyViolationRepository
                    records = SqlAlchemyViolationRepository(session).search_violations(plate.strip(), start, end, limit=None)
                    require_reviewed(session, records)
                    checkpoint()
                    ExcelExporter().export_violations(records, str(temporary))
                    count, total = len(records), sum(float(row.fine_amount or 0) for row in records)
            checkpoint()
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise OSError("Rapor üreticisi boş çıktı oluşturdu.")
            if overwrite:
                os.replace(temporary, target)
            else:
                # Atomic no-clobber publish also rejects a file created after the dialog.
                os.link(temporary, target)
                temporary.unlink()
            temporary = None
            return ReportOutput(str(target), count, total, warning)
        finally:
            if temporary is not None:
                primary = sys.exception()
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    if primary is None:
                        raise
                    primary.add_note(f"Geçici rapor dosyası silinemedi: {cleanup_error}")
