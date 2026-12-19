"""Asynchronous archive query; no ORM objects cross the thread boundary."""

from pathlib import Path
from functools import partial

from PyQt6 import uic
from PyQt6.QtCore import QCoreApplication, QDateTime, QEvent, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QHeaderView, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget, QPushButton, QInputDialog, QMessageBox, QHBoxLayout, QAbstractItemView

from cezai.ui.auth import AuthStorageError, SessionExpiredError
from cezai.ui.radar_view import RadarView


class _ArchiveQuery(QThread):
    def __init__(self, service, identity, plate, start, end):
        super().__init__()
        self.args = service, identity, plate, start, end
        self.rows, self.failure = (), None
        self.expired = False

    def run(self):
        try:
            service, identity, plate, start, end = self.args
            self.rows = service.query(identity, plate, start, end)
        except Exception as error:
            self.failure = str(error)
            self.expired = isinstance(error, SessionExpiredError)


class _EvidenceDialog(QDialog):
    """Owned, scrollable evidence viewer supporting up to 600% zoom; no DB/FS work here."""
    def __init__(self, image, record_id, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowTitle(f"Kanıt görüntüsü · İhlal #{record_id} · Eğitim amaçlı simülasyon")
        self.resize(1100, 760)
        self.setMinimumSize(480, 320)
        self.image = image.copy()
        self._pixmap = QPixmap.fromImage(self.image)
        self._zoom = 1.0
        layout = QVBoxLayout(self)

        # Zoom toolbar for inspecting small or distant plates directly on evidence snapshots
        controls = QHBoxLayout()
        zoom_in = QPushButton("Yakınlaştır (+)")
        zoom_out = QPushButton("Uzaklaştır (-)")
        zoom_reset = QPushButton("Sığdır (100%)")
        self._zoomLabel = QLabel("Sığdır")
        self._zoomLabel.setStyleSheet("color: #9fb8d8; padding: 0 8px;")
        zoom_in.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        zoom_out.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        zoom_reset.clicked.connect(lambda: self._set_zoom(1.0))
        controls.addWidget(zoom_in)
        controls.addWidget(zoom_out)
        controls.addWidget(zoom_reset)
        controls.addWidget(self._zoomLabel)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.scrollArea = QScrollArea()
        self.scrollArea.setWidgetResizable(False)
        self.scrollArea.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scrollArea.setStyleSheet("background: #080e18; border: none;")
        self.imageLabel = QLabel()
        self.imageLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imageLabel.setStyleSheet("background: #080e18;")
        self.scrollArea.setWidget(self.imageLabel)
        self.scrollArea.viewport().installEventFilter(self)
        layout.addWidget(self.scrollArea, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Kapat")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._render_pixmap()

    def _set_zoom(self, value: float):
        self._zoom = max(1.0, min(6.0, value))
        self._zoomLabel.setText("Sığdır" if self._zoom <= 1.01 else f"%{int(round(self._zoom * 100))}")
        self._render_pixmap()

    def _render_pixmap(self):
        viewport = self.scrollArea.viewport().size()
        if viewport.width() <= 0 or viewport.height() <= 0 or self._pixmap.isNull():
            return
        fitted = self._pixmap.scaled(
            viewport, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        if self._zoom <= 1.01:
            self.imageLabel.setPixmap(fitted)
            self.imageLabel.resize(fitted.size())
        else:
            target_w = max(1, int(round(fitted.width() * self._zoom)))
            target_h = max(1, int(round(fitted.height() * self._zoom)))
            scaled = self._pixmap.scaled(
                target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.imageLabel.setPixmap(scaled)
            self.imageLabel.resize(scaled.size())

    def eventFilter(self, watched, event):
        if watched is self.scrollArea.viewport():
            if event.type() == QEvent.Type.Resize:
                self._render_pixmap()
            elif event.type() == QEvent.Type.Wheel:
                delta = event.angleDelta().y()
                if delta > 0:
                    self._set_zoom(self._zoom * 1.2)
                    return True
                if delta < 0:
                    self._set_zoom(self._zoom / 1.2)
                    return True
        return super().eventFilter(watched, event)


class ArchiveView(QWidget):
    busy_changed = pyqtSignal(bool)
    session_invalidated = pyqtSignal(str)
    archive_changed = pyqtSignal()

    def __init__(self, service, identity_provider, evidence_store, parent=None):
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("archive_view.ui")), self)
        self.service, self._identity, self.evidence_store = service, identity_provider, evidence_store
        self._thread = None
        self._generation = 0
        self._rows = ()
        delete_row = QHBoxLayout()
        self.editPlateButton = QPushButton('Plakayı elle gir / düzenle')
        self.editPlateButton.setEnabled(False)
        self.deleteSelected = QPushButton('Seçilileri sil')
        self.clearArchive = QPushButton('Tüm arşivi temizle')
        delete_row.addWidget(self.editPlateButton)
        delete_row.addWidget(self.deleteSelected)
        delete_row.addWidget(self.clearArchive)
        self.archiveLayout.addLayout(delete_row)
        self.editPlateButton.clicked.connect(self.edit_plate)
        self.deleteSelected.clicked.connect(lambda: self.delete_records(False))
        self.clearArchive.clicked.connect(lambda: self.delete_records(True))
        self._image = None
        self._evidence_dialog = None
        self.evidenceLabel.installEventFilter(self)
        self.evidenceLabel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.evidenceLabel.setToolTip("Büyük görüntülemek için çift tıklayın.")
        self.archiveLayout.setStretchFactor(self.archiveTable, 2)
        self.archiveLayout.setStretchFactor(self.evidenceLabel, 3)
        self.enlargeButton.setEnabled(False)
        self.enlargeButton.clicked.connect(self.open_evidence)
        RadarView._setup_table(self.archiveTable, ["Tarih / saat", "Video", "Araç", "Track ID", "Plaka",
                                                  "Hız", "Limit", "Ceza (TL)", "Puan"])
        self.archiveTable.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.archiveTable.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.archiveTable.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((155, 160, 85, 65, 105, 75, 70, 110, 60)):
            self.archiveTable.setColumnWidth(column, width)
        self.archiveTable.itemSelectionChanged.connect(self.show_selection)
        self.searchButton.clicked.connect(self.reload)
        self.plateFilter.returnPressed.connect(self.reload)
        self.dateFilter.toggled.connect(self._date_enabled)
        now = QDateTime.currentDateTime()
        self.startDate.setDateTime(now.addDays(-7))
        self.endDate.setDateTime(now)
        self._date_enabled(False)
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)
        self.setStyleSheet("QLineEdit, QDateTimeEdit { background: #17283f; color: #e0edff; padding: 7px; border: 1px solid #34516f; }")

    @property
    def busy(self):
        return self._thread is not None

    @pyqtSlot(bool)
    def _date_enabled(self, enabled):
        self.startDate.setEnabled(enabled)
        self.endDate.setEnabled(enabled)

    def clear(self):
        self.close_evidence()
        self._rows = ()
        self.archiveTable.setRowCount(0)
        self._image = None
        self.enlargeButton.setEnabled(False)
        self.editPlateButton.setEnabled(False)
        self.evidenceLabel.clear()
        self.evidenceLabel.setText("Kanıt seçilmedi.")
        self.detailLabel.setText("Detay ve kanıt için bir ihlal seçin.")

    @staticmethod
    def _number(value, money=False):
        if value is None:
            return "—"
        if not money:
            return f"{value:.2f}".replace(".", ",")
        return f"{value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")

    def delete_records(self, all_records=False):
        if self.busy or self.service is None:
            return
        try:
            identity = self._identity()
            self.service.auth.validate_session(identity, 'settings')
            ids = [self._rows[index.row()].record_id for index in self.archiveTable.selectionModel().selectedRows()]
            count = len(self.service.query(identity, limit=None)) if all_records else len(ids)
            if not count:
                self.archiveStatus.setText('Silinecek kayıt yok.')
                return
            if QMessageBox.question(self, 'Kalıcı silme onayı', f'{count} ihlal kaydı silinecek. Onaylıyor musunuz?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            if all_records:
                value, ok = QInputDialog.getText(self, 'Tüm arşivi kalıcı temizle',
                    f'{count} kaydı silmek için TÜMÜNÜ SİL yazın:')
                if not ok or value != 'TÜMÜNÜ SİL':
                    return
            result = self.service.delete(identity, ids, all_records=all_records, confirmed=True)
            self.clear()
            self.archive_changed.emit()
            self.reload()
            message = f"{result['deleted']} kayıt silindi · {result['cleaned_files']} kanıt temizlendi."
            if result['warnings']:
                message += ' Dosya temizleme uyarıları: ' + '; '.join(result['warnings'])
                QMessageBox.warning(self, 'DB silindi; bazı kanıtlar korundu', message)
            self.detailLabel.setText(message)
        except (SessionExpiredError, AuthStorageError) as error:
            self.archiveStatus.setText('Silme yapılamadı: ' + str(error))
            self.session_invalidated.emit(str(error))
        except (ValueError, PermissionError, OSError) as error:
            self.archiveStatus.setText('Silme yapılamadı: ' + str(error))

    @pyqtSlot()
    def edit_plate(self):
        """Prompt operator to manually enter or correct the selected violation's plate."""
        if self.busy or self.service is None:
            return
        index = self.archiveTable.currentRow()
        if not 0 <= index < len(self._rows):
            self.archiveStatus.setText("Plaka düzenlemek için bir ihlal seçin.")
            return
        row = self._rows[index]
        value, ok = QInputDialog.getText(
            self,
            "Plakayı elle gir / düzenle",
            f"İhlal #{row.record_id} · Araç #{row.track_id} için Türk plakasını girin (örn: 06 ABC 123):",
            text=row.license_plate or "",
        )
        if not ok:
            return
        try:
            plate = self.service.update_plate(self._identity(), row.record_id, value)
            self.archive_changed.emit()
            self.reload()
            self.archiveStatus.setText(f"İhlal #{row.record_id} plakası '{plate}' olarak güncellendi.")
            self.archiveStatus.setStyleSheet("color: #80d6b6;")
        except (SessionExpiredError, AuthStorageError) as error:
            self.archiveStatus.setText("Plaka güncellenemedi: " + str(error))
            self.archiveStatus.setStyleSheet("color: #ff8798;")
            self.session_invalidated.emit(str(error))
        except (ValueError, PermissionError, OSError) as error:
            self.archiveStatus.setText("Plaka güncellenemedi: " + str(error))
            self.archiveStatus.setStyleSheet("color: #ff8798;")

    @pyqtSlot()
    def reload(self):
        if self.busy:
            return
        if self.service is None:
            self.archiveStatus.setText("Arşiv servisi bağlı değil.")
            return
        self.clear()
        start = self.startDate.dateTime().toPyDateTime() if self.dateFilter.isChecked() else None
        end = self.endDate.dateTime().toPyDateTime() if self.dateFilter.isChecked() else None
        self._thread = _ArchiveQuery(self.service, self._identity(), self.plateFilter.text(), start, end)
        self._generation += 1
        self._thread.finished.connect(partial(self._loaded, self._generation), Qt.ConnectionType.QueuedConnection)
        self.searchButton.setEnabled(False)
        self.archiveStatus.setText("Arşiv sorgulanıyor…")
        self.archiveStatus.setStyleSheet("color: #83b8f2;")
        self.busy_changed.emit(True)
        self._thread.start()

    def cancel(self):
        if self._thread is not None:
            self._thread.requestInterruption()  # Discard results; do not terminate SQL.

    @pyqtSlot(int)
    def _loaded(self, generation):
        if generation != self._generation or self._thread is None or not self._thread.isFinished():
            return
        thread = self._thread
        thread.wait()
        cancelled = thread.isInterruptionRequested()
        self._thread = None
        self.searchButton.setEnabled(True)
        if cancelled:
            self.clear()
            self.archiveStatus.setText("Arşiv sorgusu durduruldu.")
        elif thread.failure is not None:
            self.archiveStatus.setText("Arşiv yüklenemedi: " + thread.failure)
            self.archiveStatus.setStyleSheet("color: #ff8798;")
            if thread.expired:
                self.session_invalidated.emit(thread.failure)
        else:
            self._rows = thread.rows
            self.archiveTable.setRowCount(len(self._rows))
            names = {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}
            for row, value in enumerate(self._rows):
                RadarView._row(self.archiveTable, row, (
                    value.timestamp.strftime("%d.%m.%Y %H:%M:%S"),
                    f"#{value.video_id} · {Path(value.video_filename).name}",
                    names.get(value.vehicle_type, value.vehicle_type), value.track_id,
                    value.license_plate or "Okunamadı", self._number(value.speed), self._number(value.speed_limit),
                    self._number(value.fine_amount, True), value.penalty_points,
                ))
            self.archiveStatus.setText(f"{len(self._rows)} kayıt yüklendi (en fazla 500). Bu ekran veritabanındaki kayıtları gösterir.")
            self.archiveStatus.setStyleSheet("color: #80d6b6;")
        thread.deleteLater()
        self.busy_changed.emit(False)

    @pyqtSlot()
    def shutdown(self):
        self.close_evidence()
        self.cancel()
        if self._thread is not None:
            self._thread.wait()
            self._loaded(self._generation)

    @pyqtSlot()
    def show_selection(self):
        self.close_evidence()
        self.enlargeButton.setEnabled(False)
        self.editPlateButton.setEnabled(False)
        index = self.archiveTable.currentRow()
        if not 0 <= index < len(self._rows):
            return
        try:
            self.service.auth.validate_session(self._identity(), "violations")
        except (PermissionError, AuthStorageError) as error:
            self.clear()
            self.archiveStatus.setText(str(error))
            self.session_invalidated.emit(str(error))
            return
        row = self._rows[index]
        self.editPlateButton.setEnabled(True)
        self.detailLabel.setText(f"İhlal #{row.record_id} · Video #{row.video_id}: {row.video_filename}\n"
                                 f"Araç #{row.track_id} · Plaka: {row.license_plate or 'Okunamadı'} · {row.penalty_points} ceza puanı")
        self.detailLabel.setTextFormat(Qt.TextFormat.PlainText)
        self._image = None
        self.evidenceLabel.clear()
        if not row.evidence_path:
            self.evidenceLabel.setText("Bu kayda ait kanıt görüntüsü yok.")
            return
        try:
            path = self.evidence_store.resolve(row.evidence_path)
            image = QImage(str(path)) if path.is_file() else QImage()
            if image.isNull():
                raise ValueError("Kanıt dosyası bulunamadı veya görüntü okunamıyor.")
            self._image = image
            self.enlargeButton.setEnabled(True)
            self._scale_image()
        except (ValueError, OSError) as error:
            self.evidenceLabel.setText(str(error))

    def _scale_image(self):
        if self._image is not None:
            self.evidenceLabel.setPixmap(QPixmap.fromImage(self._image).scaled(
                self.evidenceLabel.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def eventFilter(self, watched, event):
        if watched is self.evidenceLabel and event.type() == QEvent.Type.MouseButtonDblClick:
            if event.button() == Qt.MouseButton.LeftButton:
                self.open_evidence()
                return True
        if watched is self.evidenceLabel and event.type() == QEvent.Type.Resize:
            self._scale_image()
        return super().eventFilter(watched, event)

    def open_evidence(self):
        # Reuse the live permission + root-relative path checks. Never open a stale cached file.
        self.show_selection()
        index = self.archiveTable.currentRow()
        if self._image is None or not 0 <= index < len(self._rows):
            return
        dialog = _EvidenceDialog(self._image, self._rows[index].record_id, self)
        self._evidence_dialog = dialog
        dialog.finished.connect(lambda _: self._forget_dialog(dialog))
        dialog.show()

    def _forget_dialog(self, dialog):
        if self._evidence_dialog is dialog:
            self._evidence_dialog = None

    def close_evidence(self):
        if self._evidence_dialog is not None:
            self._evidence_dialog.close()
            self._evidence_dialog = None
