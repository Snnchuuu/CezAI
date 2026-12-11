"""Presentation only: Designer layout, detached Qt images and bounded tables."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PyQt6 import uic
from PyQt6.QtCore import QEvent, Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QImage, QPixmap, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QCheckBox, QMenu
from cezai.ui.vehicle_status import vehicle_status
from PyQt6.QtWidgets import QAbstractItemView, QBoxLayout, QHeaderView, QSizePolicy, QTableWidgetItem, QWidget, QComboBox, QLineEdit, QFormLayout, QHBoxLayout, QPushButton, QDialog, QDialogButtonBox, QLabel, QMessageBox
from cezai.ui.ocr_config import OCRConfiguration

from cezai.core.pipeline import FrameResult
from cezai.core.observers import ViolationEvent


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """The returned QImage owns its storage, including for strided input arrays."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Önizleme için boş olmayan uint8 BGR görüntüsü gerekiyor.")
    rgb = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class RadarView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("radar_view.ui")), self)
        # FIX-PLATE-08: selection is snapshotted before the worker starts.
        self.ocrCombo = QComboBox()
        self.ocrCombo.addItem('EasyOCR (varsayılan)', 'easy')
        self.ocrCombo.addItem('PaddleOCR CPU — manuel doğrulamalı pilot', 'paddle-pilot')
        self.ocrPython = QLineEdit()
        self.ocrModel = QLineEdit()
        self.ocrCache = QLineEdit()
        self.ocrPython.setPlaceholderText('Harici Python çalıştırıcısı')
        self.ocrModel.setPlaceholderText('Yerel Latin model klasörü')
        self.ocrCache.setPlaceholderText('Önbellek klasörü (isteğe bağlı)')
        self.ocrForm = QWidget()
        row = QHBoxLayout(self.ocrForm)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel('OCR profili'))
        row.addWidget(self.ocrCombo, 1)
        self.ocrPathsButton = QPushButton('OCR yolları…')
        row.addWidget(self.ocrPathsButton)
        self.showROI = QCheckBox('Alanı göster')
        self.showROI.setChecked(True)
        self.onlyROI = QCheckBox('Sadece alan içi')
        row.addWidget(self.showROI)
        row.addWidget(self.onlyROI)
        legend = QPushButton('Renkler')
        legend.setToolTip('Gri: alan dışı · Sarı: güncel ölçüm yok · Yeşil: uygun · Turuncu: limit aşımı · Kırmızı: ceza')
        menu = QMenu(legend)
        for label, color in [('Alan dışında', '#9CA3AF'), ('Güncel ölçüm yok', '#EAB308'),
                             ('Sınıra uygun', '#22C55E'), ('Ceza eşiği altında', '#F97316'),
                             ('Cezaya tabi', '#EF4444')]:
            action = menu.addAction('● ' + label)
            action.setEnabled(False)
        legend.setMenu(menu)
        row.addWidget(legend)
        self.showROI.toggled.connect(self._refresh_presentation)
        self.onlyROI.toggled.connect(self._refresh_presentation)
        # FIX-PLATE-08: keep path editors out of the video area's minimum height.
        self.ocrPathsDialog = QDialog(self)
        self.ocrPathsDialog.setWindowTitle('Harici OCR yolları')
        self.ocrPathsDialog.resize(720, 210)
        form = QFormLayout(self.ocrPathsDialog)
        for label, widget in [('Paddle Python', self.ocrPython),
                              ('Paddle model', self.ocrModel), ('Paddle önbellek', self.ocrCache)]:
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText('Kaydet')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('Vazgeç')
        buttons.accepted.connect(self._save_ocr_paths)
        buttons.rejected.connect(self.ocrPathsDialog.reject)
        form.addRow(buttons)
        self.ocrPathsButton.clicked.connect(self._open_ocr_paths)
        self.radarLayout.insertWidget(1, self.ocrForm)
        self.ocr_configuration_error = ''
        try:
            config = OCRConfiguration.from_environment()
            self.ocrPython.setText(config.worker_python)
            self.ocrModel.setText(config.model_directory)
            self.ocrCache.setText(config.cache_directory)
        except (OSError, ValueError, TypeError) as error:
            self.ocr_configuration_error = str(error)
            self.ocrForm.setToolTip('OCR yapılandırması okunamadı: ' + str(error))
        self._image = None
        self._violation_count = 0
        self._preview_started = None
        self._preview_count = 0
        self._last_metrics_update = None
        self._last_result = None
        self._wide_layout = None
        self._compact_layout = None
        self.videoLabel.installEventFilter(self)
        self.previewMeta.setWordWrap(True)
        self.limitValue.setWordWrap(True)
        for card in (self.vehicleCard, self.violationCard, self.limitCard):
            card.setProperty("card", True)
        for label in (self.vehicleCaption, self.violationCaption, self.limitCaption):
            label.setProperty("role", "caption")
        for label in (self.vehicleCount, self.violationCount, self.limitValue):
            label.setProperty("role", "metric")
        for label in (self.vehiclesTitle, self.violationsTitle):
            label.setProperty("role", "section")
        self._setup_table(self.vehicleTable, ["Takip ID", "Araç", "Plaka", "Hız", "Limit", "Ölçüm"])
        self._setup_table(self.violationTable, ["Saat", "Takip ID", "Plaka", "Hız", "Tutar"])
        for table, widths in ((self.vehicleTable, (65, 85, 105, 65, 65, 125)),
                              (self.violationTable, (80, 70, 105, 75, 115))):
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            table.horizontalHeader().setStretchLastSection(True)
            for column, width in enumerate(widths):
                table.setColumnWidth(column, width)
        self.workSplitter.setStretchFactor(0, 4)
        self.workSplitter.setStretchFactor(1, 1)
        self.videoLayout.setStretchFactor(self.videoLabel, 1)
        self.radarLayout.setStretchFactor(self.workSplitter, 1)
        self._arrange_workspace()

    def _arrange_workspace(self):
        wide = self.width() >= 1250
        compact = self.width() < 1000
        if wide == self._wide_layout and compact == self._compact_layout:
            return
        self._wide_layout = wide
        self._compact_layout = compact
        self.tablesPanel.setMinimumWidth(525 if wide else 0)
        for card in (self.vehicleCard, self.violationCard, self.limitCard):
            card.setProperty("compact", compact)
        for label in (self.vehicleCaption, self.violationCaption, self.limitCaption):
            label.setSizePolicy(QSizePolicy.Policy.Fixed if compact else QSizePolicy.Policy.Preferred,
                                QSizePolicy.Policy.Preferred)
        for label in (self.vehicleCount, self.violationCount, self.limitValue):
            label.style().unpolish(label)
            label.style().polish(label)
        for layout in (self.vehicleCardLayout, self.violationCardLayout, self.limitCardLayout):
            layout.setDirection(QBoxLayout.Direction.LeftToRight if compact else QBoxLayout.Direction.TopToBottom)
            layout.setContentsMargins(*((8, 5, 8, 5) if compact else (9, 9, 9, 9)))
        self.workSplitter.setOrientation(Qt.Orientation.Horizontal if wide else Qt.Orientation.Vertical)
        self.tablesLayout.setDirection(QBoxLayout.Direction.TopToBottom if wide else QBoxLayout.Direction.LeftToRight)
        extent = max(600, self.width() if wide else self.height())
        self.workSplitter.setSizes([round(extent * .72), round(extent * .28)])

    def ocr_configuration(self):
        return OCRConfiguration(self.ocrCombo.currentData(), self.ocrPython.text().strip(),
                                self.ocrModel.text().strip(), self.ocrCache.text().strip())

    def _save_ocr_paths(self):
        try:
            self.ocr_configuration().save_paths()
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, 'OCR yolları kaydedilemedi', str(error))
            return
        self.ocrPathsDialog.accept()

    def _open_ocr_paths(self):
        previous = [field.text() for field in (self.ocrPython, self.ocrModel, self.ocrCache)]
        if self.ocrPathsDialog.exec() != QDialog.DialogCode.Accepted:
            for field, value in zip((self.ocrPython, self.ocrModel, self.ocrCache), previous):
                field.setText(value)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "workSplitter") and hasattr(self, "_wide_layout"):
            self._arrange_workspace()

    @staticmethod
    def _setup_table(table, headers) -> None:
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(31)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)

    @staticmethod
    def _row(table, row: int, values, color: str | None = None) -> None:
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            if color:
                item.setForeground(QColor(color))
            table.setItem(row, column, item)

    def reset(self) -> None:
        self._image = None
        self.videoLabel.clear()
        self.videoLabel.setText("Görüntü akışı bekleniyor…")
        self.previewMeta.setText("VİDEO ÖNİZLEME · Hazırlanıyor")
        self.vehicleTable.setRowCount(0)
        self.violationTable.setRowCount(0)
        self.vehicleCount.setText("0")
        self.violationCount.setText("0")
        self._violation_count = 0
        self._preview_started = None
        self._preview_count = 0
        self._last_metrics_update = None
        self._last_result = None
        self.previewMeta.setText("Kaynak video FPS: — · Analiz FPS: — · Önizleme FPS: — · Modeller hazırlanıyor")
        self.set_alarm(False, "● Alarm yok · Yeni ihlal bildirimi bekleniyor")

    def set_alarm(self, active: bool, text: str) -> None:
        self.alarmLabel.setProperty("alarm", active)
        self.alarmLabel.setText(text)
        self.alarmLabel.style().unpolish(self.alarmLabel)
        self.alarmLabel.style().polish(self.alarmLabel)

    def show_frame(self, result: FrameResult) -> None:
        self._last_result = result
        self._render_presentation()
        self._scale_image()
        now = perf_counter()
        if self._preview_started is None:
            self._preview_started = now
        self._preview_count += 1
        self._last_result = result
        self._update_metrics(now)
        self._populate_vehicle_rows(result)

    def _populate_vehicle_rows(self, result):
        observations = self._visible_observations(result)
        self.vehicleCount.setText(str(len(observations)))
        limits = sorted({observation.speed_limit for observation in result.vehicles})
        self.limitValue.setText(" / ".join(f"{value:g}" for value in limits) + " km/sa" if limits else "—")
        self.vehicleTable.setRowCount(len(observations))
        names = {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}
        for row, observation in enumerate(observations):
            measurement = observation.measurement
            fresh = measurement.penalty_eligible
            speed = "—" if measurement.display_speed is None else f"{measurement.display_speed:.2f}".replace(".", ",")
            if not fresh and measurement.display_speed is not None:
                speed += " (son)"
            color, status = vehicle_status(observation)
            self._row(self.vehicleTable, row, (
                observation.track_id, names.get(observation.vehicle_type, observation.vehicle_type),
                observation.license_plate or (f'Aday: {observation.plate_candidate} · MANUEL'
                    if observation.plate_candidate else "Okunamadı"), speed,
                f"{observation.speed_limit:g}", status,
            ), color)

    def _visible_observations(self, result):
        return tuple(o for o in result.vehicles if not self.onlyROI.isChecked() or (
            o.inside_measurement_area is not False and o.measurement.reason != 'outside_measurement_area'))

    def _render_presentation(self):
        # Render only the bounded preview. Original frames/evidence are never modified.
        result = self._last_result
        self._image = bgr_to_qimage(result.frame)
        painter = QPainter(self._image)
        width, height = self._image.width(), self._image.height()
        if self.showROI.isChecked() and result.normalized_roi:
            painter.setPen(QPen(QColor('#3B82F6'), 2))
            painter.setBrush(QColor(59, 130, 246, 38))
            painter.drawPolygon(QPolygonF([QPointF(x * width, y * height) for x, y in result.normalized_roi]))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for o in self._visible_observations(result):
            if o.normalized_bbox is None:
                continue
            x1, y1, x2, y2 = o.normalized_bbox
            color, status = vehicle_status(o)
            painter.setPen(QPen(QColor(color), 2))
            painter.drawRect(QRectF(x1 * width, y1 * height, (x2-x1) * width, (y2-y1) * height))
            painter.drawText(QPointF(x1 * width, max(14, y1 * height - 4)), f'#{o.track_id} · {status}')
        painter.end()

    def _refresh_presentation(self):
        if self._last_result is not None:
            # Toggles must not alter FPS timing/counts, including a paused preview.
            self._render_presentation()
            self._scale_image()
            self._populate_vehicle_rows(self._last_result)

    def _update_metrics(self, now, *, force=False):
        if self._last_result is None:
            return
        if not force and self._last_metrics_update is not None and now - self._last_metrics_update < .5:
            return
        self._last_metrics_update = now
        result = self._last_result
        source = f"{result.source_fps:.2f}" if result.source_fps is not None else "—"
        analysis = (f"{result.processed_frames / result.analysis_seconds:.2f}"
                    if result.processed_frames > 0 and result.analysis_seconds > 0 else "—")
        elapsed = now - self._preview_started
        preview = f"{(self._preview_count - 1) / elapsed:.2f}" if elapsed > 0 and self._preview_count > 1 else "—"
        text = (f"Kaynak video FPS: {source} · Analiz FPS: {analysis} · Önizleme FPS: {preview}"
                f" · Kare {result.frame_idx} · {result.video_time_seconds:.1f} sn")
        self.previewMeta.setText(text.replace(".", ","))

    def finish_metrics(self):
        # Flush once at completion; ordinary metric label updates are limited to 2 Hz.
        self._update_metrics(perf_counter(), force=True)

    def show_violation(self, event: ViolationEvent, *, demo: bool) -> None:
        self._violation_count += 1
        self.violationCount.setText(str(self._violation_count))
        self.violationTable.insertRow(0)
        amount = f"{event.fine_amount:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
        self._row(self.violationTable, 0, (
            event.timestamp.strftime("%H:%M:%S"), event.track_id,
            event.license_plate or "Okunamadı", f"{event.speed:.2f}".replace(".", ","),
            amount + " TL",
        ), "#ff8798")
        if self.violationTable.rowCount() > 100:
            self.violationTable.removeRow(100)
        prefix = "DEMO · " if demo else ""
        record = (f"DB kaydı #{event.database_record_id} doğrulandı"
                  if not demo and isinstance(event.database_record_id, int) else "DB kaydı doğrulanmadı")
        if not demo and self.ocrCombo.currentData() == 'paddle-pilot':
            record += ' · Manuel plaka doğrulaması bekliyor; gönderilemez'
        self.set_alarm(True, f"● {prefix}İhlal bildirimi · Araç #{event.track_id} · {record}")

    def _scale_image(self) -> None:
        if self._image is not None:
            pixmap = QPixmap.fromImage(self._image).scaled(
                self.videoLabel.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.videoLabel.setPixmap(pixmap)

    def eventFilter(self, watched, event):
        if watched is self.videoLabel and event.type() == QEvent.Type.Resize:
            self._scale_image()
        return super().eventFilter(watched, event)
