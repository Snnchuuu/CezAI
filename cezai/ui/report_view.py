"""Designer reporting screen; only detached values leave the report thread."""
from pathlib import Path
from functools import partial
from PyQt6 import uic
from PyQt6.QtCore import QCoreApplication, QDateTime, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QFileDialog, QHeaderView, QMessageBox
from cezai.ui.auth import AuthStorageError, SessionExpiredError
from cezai.ui.archive_view import ArchiveView
from cezai.ui.radar_view import RadarView
from cezai.ui.reporting import ReportCancelled


class _ReportTask(QThread):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.result = None
        self.failure = None
        self.expired = False
        self.cancelled = False

    def run(self):
        try:
            self.result = self.operation(self.isInterruptionRequested)
        except ReportCancelled:
            self.cancelled = True
        except Exception as error:
            self.failure = str(error)
            self.expired = isinstance(error, (SessionExpiredError, AuthStorageError))


class ReportView(QWidget):
    busy_changed = pyqtSignal(bool)
    session_invalidated = pyqtSignal(str)

    def __init__(self, service, identity_provider, parent=None):
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_suffix(".ui")), self)
        self.service, self._identity = service, identity_provider
        self._thread = None
        self._rows = ()
        self._generation = 0
        RadarView._setup_table(self.reportTable, ["İhlal no", "Tarih / saat", "Plaka", "Araç", "Hız", "Limit", "Ceza (TL)", "Puan"])
        self.reportTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.reportTable.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((75, 155, 115, 95, 85, 75, 120, 65)):
            self.reportTable.setColumnWidth(column, width)
        self.searchButton.clicked.connect(self.reload)
        self.plateFilter.returnPressed.connect(self.reload)
        self.pdfButton.clicked.connect(lambda: self.export("pdf"))
        self.excelButton.clicked.connect(lambda: self.export("xlsx"))
        self.cancelButton.clicked.connect(self.cancel)
        self.reportTable.itemSelectionChanged.connect(self._controls)
        self.dateFilter.toggled.connect(self._controls)
        now = QDateTime.currentDateTime()
        self.startDate.setDateTime(now.addDays(-7))
        self.endDate.setDateTime(now)
        self.setStyleSheet("QLineEdit, QDateTimeEdit { background: #17283f; color: #e0edff; padding: 7px; border: 1px solid #34516f; }")
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)
        for signal in (self.plateFilter.textChanged, self.dateFilter.toggled,
                       self.startDate.dateTimeChanged, self.endDate.dateTimeChanged):
            signal.connect(self._filters_changed)
        self._controls()

    def _filters_changed(self):
        if not self.busy:
            self.clear()
            self.reportStatus.setText("Filtre değişti; listeyi yenileyin.")

    @property
    def busy(self):
        return self._thread is not None

    def _controls(self):
        busy = self.busy
        for widget in (self.searchButton, self.plateFilter, self.dateFilter):
            widget.setEnabled(not busy)
        self.startDate.setEnabled(not busy and self.dateFilter.isChecked())
        self.endDate.setEnabled(not busy and self.dateFilter.isChecked())
        self.pdfButton.setEnabled(not busy and 0 <= self.reportTable.currentRow() < len(self._rows))
        self.excelButton.setEnabled(not busy and bool(self._rows))
        self.cancelButton.setEnabled(busy)

    def _authorize(self):
        if self.service is None:
            self.reportStatus.setText("Rapor servisi bağlı değil.")
            return False
        try:
            self.service.auth.validate_session(self._identity(), "reports")
            return True
        except (PermissionError, AuthStorageError) as error:
            self.reportStatus.setText(str(error))
            if isinstance(error, (SessionExpiredError, AuthStorageError)):
                self.session_invalidated.emit(str(error))
            return False

    def _filters(self):
        return dict(plate=self.plateFilter.text(),
                    start=self.startDate.dateTime().toPyDateTime() if self.dateFilter.isChecked() else None,
                    end=self.endDate.dateTime().toPyDateTime() if self.dateFilter.isChecked() else None)

    def clear(self):
        self._rows = ()
        self.reportTable.setRowCount(0)
        self.summaryLabel.setText("0 kayıt · Toplam: 0,00 TL")
        self._controls()

    def _start(self, kind, operation):
        self._thread = _ReportTask(operation)
        self._generation += 1
        self._thread.finished.connect(partial(self._finished, self._generation, kind), Qt.ConnectionType.QueuedConnection)
        self.reportStatus.setText("Rapor işlemi devam ediyor…")
        self.reportStatus.setStyleSheet("color: #83b8f2;")
        self._controls()
        self.busy_changed.emit(True)
        self._thread.start()

    def reload(self):
        if self.busy or not self._authorize():
            return
        self.clear()
        identity, filters = self._identity(), self._filters()
        self._start("query", lambda stop: self.service.query(identity, **filters))

    def export(self, kind):
        if self.busy or not self._authorize():
            return
        selected = self.reportTable.currentRow()
        if kind == "pdf" and not 0 <= selected < len(self._rows):
            self.reportStatus.setText("Önce bir ihlal seçin.")
            return
        identity = self._identity()
        filters = self._filters()
        path, _ = QFileDialog.getSaveFileName(self, "Raporu kaydet", "ihlal_raporu." + kind,
                                             "PDF (*.pdf)" if kind == "pdf" else "Excel (*.xlsx)",
                                             options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != "." + kind:
            target = target.with_name(target.name + "." + kind)
        overwrite = target.exists()
        if overwrite and QMessageBox.question(self, "Üzerine yazma onayı", "Dosya mevcut. Üzerine yazılsın mı?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        # Modal dialogs process events: re-check auth and busy after returning.
        if self.busy or not self._authorize():
            return
        record_id = self._rows[selected].record_id if kind == "pdf" else None
        self._start(kind, lambda stop: self.service.export(identity, kind, str(target), record_id=record_id,
                    overwrite=overwrite, should_stop=stop, **filters))

    def cancel(self):
        if self._thread is not None:
            self._thread.requestInterruption()
            self.reportStatus.setText("Durduruluyor; devam eden dosya üretiminin güvenli bitişi bekleniyor…")

    def _finished(self, generation, kind):
        if generation != self._generation or self._thread is None or not self._thread.isFinished():
            return
        thread = self._thread
        thread.wait()
        self._thread = None
        if thread.failure is not None:
            self.reportStatus.setText("Rapor işlemi başarısız: " + thread.failure)
            self.reportStatus.setStyleSheet("color: #ff8798;")
            if thread.expired:
                self.session_invalidated.emit(thread.failure)
        elif thread.cancelled or (kind == "query" and thread.isInterruptionRequested()):
            self.reportStatus.setText("Rapor işlemi durduruldu. Çıktı yayımlanmadı.")
        elif kind == "query":
            self._rows = thread.result
            self.reportTable.setRowCount(len(self._rows))
            for index, row in enumerate(self._rows):
                RadarView._row(self.reportTable, index, (row.record_id, row.timestamp.strftime("%d.%m.%Y %H:%M:%S"),
                    row.license_plate or "Okunamadı",
                    {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}.get(row.vehicle_type, row.vehicle_type), ArchiveView._number(row.speed),
                    ArchiveView._number(row.speed_limit), ArchiveView._number(row.fine_amount, True), row.penalty_points))
            total = sum(float(row.fine_amount or 0) for row in self._rows)
            self.summaryLabel.setText(f"{len(self._rows)} kayıt · Toplam: {ArchiveView._number(total, True)} TL")
            self.reportStatus.setText("Tüm filtrelenmiş kayıtlar listelendi. Excel, aktarım anındaki filtre sonucunun tamamını içerir.")
        else:
            output = thread.result
            self.reportStatus.setText(f"{output.count} kayıt aktarıldı: {output.path}" + (" · " + output.warning if output.warning else ""))
            self.reportStatus.setStyleSheet("color: #80d6b6;")
        thread.deleteLater()
        self._controls()
        self.busy_changed.emit(False)

    def shutdown(self):
        self.cancel()
        if self._thread is not None:
            self._thread.wait()
            # finished is delivered queued; process synchronously when the app is exiting.
            self._finished(self._generation, "query" if isinstance(self._thread.result, tuple) else "export")
