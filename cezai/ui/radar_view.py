"""Presentation only: Designer layout, detached Qt images and bounded tables."""

from pathlib import Path
from time import perf_counter

import numpy as np
from PyQt6 import uic
from PyQt6.QtCore import QEvent, Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QIcon, QImage, QPixmap, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QBoxLayout, QCheckBox, QHeaderView, QHBoxLayout, QMenu,
    QPushButton, QSizePolicy, QTableWidgetItem, QWidget,
)
from cezai.ui.vehicle_status import vehicle_status

from cezai.core.pipeline import FrameResult
from cezai.core.observers import ViolationEvent


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """The returned QImage owns its storage, including for strided input arrays."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("Önizleme için boş olmayan uint8 BGR görüntüsü gerekiyor.")
    bgr = np.ascontiguousarray(frame)
    height, width = bgr.shape[:2]
    return QImage(bgr.data, width, height, bgr.strides[0], QImage.Format.Format_BGR888).copy()


_VEHICLE_TYPE_NAMES = {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}
_QCOLOR_CACHE: dict[str, QColor] = {}
_QPEN_CACHE: dict[str, QPen] = {}


def _cached_qcolor(color: str) -> QColor:
    cached = _QCOLOR_CACHE.get(color)
    if cached is None:
        cached = QColor(color)
        _QCOLOR_CACHE[color] = cached
    return cached


def _cached_qpen(color: str) -> QPen:
    cached = _QPEN_CACHE.get(color)
    if cached is None:
        cached = QPen(_cached_qcolor(color), 2)
        _QPEN_CACHE[color] = cached
    return cached


class RadarView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("radar_view.ui")), self)
        self.displayControls = QWidget()
        row = QHBoxLayout(self.displayControls)
        row.setContentsMargins(0, 0, 0, 0)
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
            dot = QPixmap(16, 16)
            dot.fill(Qt.GlobalColor.transparent)
            painter = QPainter(dot)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(2, 2, 12, 12)
            painter.end()
            icon = QIcon(dot)
            # Supply the original pixels so Qt won't gray out the disabled icon.
            icon.addPixmap(dot, QIcon.Mode.Disabled)
            action = menu.addAction(icon, label)
            action.setIconVisibleInMenu(True)
            action.setEnabled(False)
        legend.setMenu(menu)
        row.addWidget(legend)
        self.showROI.toggled.connect(self._refresh_presentation)
        self.onlyROI.toggled.connect(self._refresh_presentation)
        self.radarLayout.insertWidget(1, self.displayControls)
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
        qcolor = _cached_qcolor(color) if color else None
        for column, value in enumerate(values):
            item = table.item(row, column)
            if item is None:
                item = QTableWidgetItem()
                table.setItem(row, column, item)
            text = str(value)
            if item.text() != text:
                item.setText(text)
                item.setToolTip(text)
            if qcolor is not None and item.foreground().color() != qcolor:
                item.setForeground(qcolor)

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
        self._update_metrics(now)
        self._populate_vehicle_rows(result)

    def _populate_vehicle_rows(self, result):
        observations = self._visible_observations(result)
        self.vehicleCount.setText(str(len(observations)))
        limits = sorted({observation.speed_limit for observation in result.vehicles})
        self.limitValue.setText(" / ".join(f"{value:g}" for value in limits) + " km/sa" if limits else "—")
        table = self.vehicleTable
        table.setUpdatesEnabled(False)
        try:
            selected = table.item(table.currentRow(), 0) if table.selectedItems() else None
            selected_id = selected.text() if selected else None
            table.setRowCount(len(observations))
            if selected_id is not None:
                index = next((i for i, o in enumerate(observations) if str(o.track_id) == selected_id), None)
                if index is None:
                    table.clearSelection()
                elif index != table.currentRow():
                    table.selectRow(index)
            for row, observation in enumerate(observations):
                measurement = observation.measurement
                fresh = measurement.penalty_eligible
                speed = "—" if measurement.display_speed is None else f"{measurement.display_speed:.2f}".replace(".", ",")
                if not fresh and measurement.display_speed is not None:
                    speed += " (son)"
                color, status = vehicle_status(observation)
                if getattr(self, "estimated", False) and observation.measurement.penalty_eligible:
                    status = "Tahmini hız"
                self._row(table, row, (
                    observation.track_id, _VEHICLE_TYPE_NAMES.get(observation.vehicle_type, observation.vehicle_type),
                    observation.license_plate or "Okunamadı", speed,
                    f"{observation.speed_limit:g}", status,
                ), color)
        finally:
            table.setUpdatesEnabled(True)
        # Live-update "Okunamadı" cells in the recent violations table once a tracked
        # vehicle approaches and its license plate is confirmed.
        confirmed_plates = {
            str(o.track_id): o.license_plate
            for o in result.vehicles
            if o.license_plate
        }
        if confirmed_plates and self.violationTable.rowCount() > 0:
            for vrow in range(self.violationTable.rowCount()):
                tid_item = self.violationTable.item(vrow, 1)
                plate_item = self.violationTable.item(vrow, 2)
                if tid_item and plate_item and plate_item.text() == "Okunamadı":
                    plate = confirmed_plates.get(tid_item.text())
                    if plate:
                        plate_item.setText(plate)

    def _visible_observations(self, result):
        if not self.onlyROI.isChecked():
            return result.vehicles
        return tuple(o for o in result.vehicles if o.inside_measurement_area is not False
                     and o.measurement.reason != 'outside_measurement_area')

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
            if getattr(self, "estimated", False) and o.measurement.penalty_eligible:
                status = "Tahmini hız"
            painter.setPen(_cached_qpen(color))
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
        result = self._last_result
        if force or self._last_metrics_update is None or now - self._last_metrics_update >= .5:
            self._last_metrics_update = now
            source = f"{result.source_fps:.2f}" if result.source_fps is not None else "—"
            analysis = (f"{result.processed_frames / result.analysis_seconds:.2f}"
                        if result.processed_frames > 0 and result.analysis_seconds > 0 else "—")
            elapsed = now - self._preview_started
            preview = f"{(self._preview_count - 1) / elapsed:.2f}" if elapsed > 0 and self._preview_count > 1 else "—"
            self._fps_text = (f"Kaynak video FPS: {source} · Analiz FPS: {analysis} · "
                              f"Önizleme FPS: {preview}")
        text = f"{self._fps_text} · Kare {result.frame_idx} · {result.video_time_seconds:.1f} sn"
        self.previewMeta.setText(text.replace(".", ","))

    def finish_metrics(self):
        # Flush once at completion; ordinary metric label updates are limited to 2 Hz.
        self._update_metrics(perf_counter(), force=True)

    def show_violation(self, event: ViolationEvent) -> None:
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
        record = (f"DB kaydı #{event.database_record_id} doğrulandı"
                  if isinstance(event.database_record_id, int) else "DB kaydı doğrulanmadı")
        self.set_alarm(True, f"● İhlal bildirimi · Araç #{event.track_id} · {record}")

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
