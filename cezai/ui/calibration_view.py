"""Interactive calibration, with all points stored in original image pixels."""

from pathlib import Path

from PyQt6 import uic
from PyQt6.QtCore import QLocale, QPointF, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from cezai.core.exceptions import CalibrationError
from cezai.core.observers import ViolationSubject
from cezai.core.pipeline import FrameResult
from cezai.ui.calibration import CalibrationData, image_rect, viewport_to_pixel
from cezai.ui.radar_view import bgr_to_qimage
from cezai.vision.auto_calibration import suggest_calibration
from cezai.vision.video_reader import VideoReader


class CalibrationCanvas(QWidget):
    point_selected = pyqtSignal(float, float)
    point_moved = pyqtSignal(int, float, float)
    outside_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 200)
        self._drag = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = None
        self.points = ()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#080e18"))
        if self.image is None:
            painter.setPen(QColor("#8199b7"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "İlk video karesi bekleniyor")
            return
        left, top, width, height = image_rect(self.width(), self.height(), self.image.width(), self.image.height())
        painter.drawImage(QRectF(left, top, width, height), self.image)
        polygon = QPolygonF([QPointF(left + x * width / self.image.width(),
                                    top + y * height / self.image.height()) for x, y in self.points])
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#58a5ff"), 2))
        if len(polygon) == 4:
            painter.setBrush(QColor(50, 138, 245, 65))
            painter.drawPolygon(polygon)
            for index, label in enumerate(("Genişlik", "Uzunluk")):
                mid = (polygon[index] + polygon[index + 1]) / 2
                rect = QRectF(max(0, min(mid.x() - 38, self.width() - 76)),
                              max(0, min(mid.y() - 12, self.height() - 24)), 76, 24)
                painter.fillRect(rect, QColor("#14233b"))
                painter.setPen(QColor("#e1efff"))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
        elif len(polygon) > 1:
            painter.drawPolyline(polygon)
        for number, point in enumerate(polygon, 1):
            painter.setBrush(QColor("#236dc6"))
            painter.setPen(QPen(QColor("#c6e0ff"), 1))
            painter.drawEllipse(point, 11, 11)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(QRectF(point.x() - 11, point.y() - 11, 22, 22),
                             Qt.AlignmentFlag.AlignCenter, str(number))

    def mousePressEvent(self, event) -> None:
        if self.image is None or not self.isEnabled() or event.button() != Qt.MouseButton.LeftButton:
            return
        self._drag = None
        left, top, w, h = image_rect(self.width(), self.height(), self.image.width(), self.image.height())
        for idx, (x, y) in enumerate(self.points):
            pos = QPointF(left + x * w / self.image.width(), top + y * h / self.image.height())
            if (pos - event.position()).manhattanLength() <= 14:
                self._drag = idx
                return
        point = viewport_to_pixel(event.position().x(), event.position().y(), self.width(), self.height(),
                                  self.image.width(), self.image.height())
        if point is None:
            self.outside_clicked.emit()
        else:
            self.point_selected.emit(*point)

    def mouseMoveEvent(self, event):
        if self._drag is None or self.image is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        p = viewport_to_pixel(event.position().x(), event.position().y(), self.width(), self.height(),
                              self.image.width(), self.image.height())
        if p is not None:
            self.point_moved.emit(self._drag, *p)

    def mouseReleaseEvent(self, event):
        self._drag = None


class CalibrationView(QWidget):
    calibration_changed = pyqtSignal(object)  # CalibrationData or None (invalidated)

    def __init__(self, permission_check=lambda: False, parent=None) -> None:
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("calibration_view.ui")), self)
        self._permission_check = permission_check
        self._locked = False
        self.video_path = None
        self.data = None
        self._width_value = self._length_value = 0.0
        self.canvas = CalibrationCanvas(self)
        self.imageLayout.addWidget(self.canvas)
        self.calibrationLayout.setStretchFactor(self.imageContainer, 1)
        self.canvas.point_moved.connect(self.move_point)
        self.pointIndex.currentIndexChanged.connect(self._sync_coordinates)
        self.suggestProgress.setStyleSheet(
            "QProgressBar { background: #101d30; color: #edf5ff; border: 1px solid #30435e;"
            " border-radius: 5px; text-align: center; min-height: 22px; }"
            "QProgressBar::chunk { background: #23599b; border-radius: 4px; }")
        self.editButton.clicked.connect(self._edit_point)
        self.set_suggesting(False)
        self._manual_geometry()
        self.canvas.point_selected.connect(self.add_point)
        self.canvas.outside_clicked.connect(lambda: self.set_status("Görüntü dışındaki boş alana nokta seçilemez.", True))
        self.undoButton.clicked.connect(self.undo)
        self.clearButton.clicked.connect(self.clear_points)
        self.applyButton.clicked.connect(self.apply)
        self.widthInput.valueChanged.connect(self._measure_changed)
        self.lengthInput.valueChanged.connect(self._measure_changed)
        locale = QLocale("tr_TR")
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator | QLocale.NumberOption.OmitGroupSeparator)
        for spin in (self.widthInput, self.lengthInput, self.pointX, self.pointY):
            spin.setLocale(locale)
            spin.setGroupSeparatorShown(False)
        self._refresh()

    def set_suggesting(self, active):
        self.suggestProgress.setVisible(active)
        self.cancelButton.setVisible(active)
        self.cancelButton.setEnabled(active)
        if active:
            self.suggestProgress.setRange(0, 0)

    def _manual_geometry(self):
        self.geometryLabel.setText("Geometri güveni: Manuel seçim · Otomatik değerlendirme yok.")

    def show_suggestion(self, result):
        if not self._editable() or not self.has_frame:
            return
        if not result.points:
            self.set_status(f"Geometri güveni: {result.confidence} · {result.reason} Seçim korundu.", True)
            return
        self._invalidate()
        self.canvas.points = result.points
        self.pointIndex.setCurrentIndex(0)
        self.widthInput.setValue(0)
        self.lengthInput.setValue(0)
        self.geometryLabel.setText(f"Geometri güveni: {result.confidence} · {result.reason}")
        self.set_status("Öneri uygulanmadı. Noktaları kontrol edin ve gerçek ölçüleri girin.")
        self._refresh()

    def _sync_coordinates(self):
        index = self.pointIndex.currentIndex()
        if not self.has_frame or not 0 <= index < len(self.canvas.points):
            return
        x, y = self.canvas.points[index]
        for spin, value, limit in ((self.pointX, x, self.canvas.image.width()),
                                   (self.pointY, y, self.canvas.image.height())):
            spin.setMaximum(limit - .0001)
            spin.setValue(value)

    def _edit_point(self):
        self.move_point(self.pointIndex.currentIndex(), self.pointX.value(), self.pointY.value())

    def move_point(self, index, x, y):
        points = self.canvas.points
        if not self._editable() or not self.has_frame or not 0 <= index < len(points):
            return
        if not (0 <= x < self.canvas.image.width() and 0 <= y < self.canvas.image.height()):
            return
        if (x, y) in points:
            self._sync_coordinates()
            self.set_status("Nokta değişmedi veya başka bir noktayla çakışıyor.", True)
            return
        self.canvas.points = points[:index] + ((x, y),) + points[index + 1:]
        self.pointIndex.setCurrentIndex(index)
        self._manual_geometry()
        self._invalidate()
        self._refresh()
        self.set_status("Nokta değişti. Ölçüleri yeniden kontrol edin.")

    @property
    def has_frame(self) -> bool:
        return self.canvas.image is not None

    def set_video(self, path: str | None) -> None:
        """Owner-driven invalidation; no video decoding occurs on the UI thread."""
        if self._locked and path is not None:
            self.set_status("Aktif işlem sırasında video değiştirilemez.", True)
            return
        self.video_path = str(Path(path).resolve()) if path else None
        self.canvas.image = None
        self.canvas.points = ()
        self._manual_geometry()
        self.widthInput.blockSignals(True)
        self.lengthInput.blockSignals(True)
        self.widthInput.setValue(0)
        self.lengthInput.setValue(0)
        self._width_value = self._length_value = 0.0
        self.widthInput.blockSignals(False)
        self.lengthInput.blockSignals(False)
        self._invalidate()
        self.sourceLabel.setText(Path(path).name if path else "Önce radar ekranındaki “Video seç” düğmesini kullanın.")
        self.set_status("Kalibrasyon uygulanmadı. Yol ölçüleri kullanıcı tarafından girilmelidir.")
        self._refresh()

    def set_frame(self, path: str, frame) -> None:
        if self.video_path != str(Path(path).resolve()):
            return  # Never apply a late preview from another video.
        self.canvas.image = bgr_to_qimage(frame)
        self.canvas.points = ()
        self._manual_geometry()
        self._invalidate()
        self._refresh()

    def set_locked(self, locked: bool) -> None:
        if self._locked != locked:
            self._locked = locked
            self._refresh()

    def set_status(self, message: str, error: bool = False) -> None:
        self.calibrationStatus.setText(message)
        self.calibrationStatus.setStyleSheet("color: #ff8798;" if error else "color: #8fb8e8;")

    def _editable(self) -> bool:
        return not self._locked and self._permission_check()

    def _invalidate(self) -> None:
        self.data = None
        self.calibration_changed.emit(None)

    def _refresh(self) -> None:
        editable = self._editable() and self.has_frame
        self.canvas.setEnabled(editable)
        self.suggestButton.setEnabled(editable)
        for control in (self.pointIndex, self.pointX, self.pointY, self.editButton):
            control.setEnabled(editable and bool(self.canvas.points))
        count = len(self.canvas.points)
        if self.pointIndex.count() != count:
            self.pointIndex.clear()
            self.pointIndex.addItems([f"Nokta {i+1}" for i in range(count)])
            self.pointIndex.setCurrentIndex(count - 1)
        self._sync_coordinates()
        entered = self.widthInput.value() > 0 and self.lengthInput.value() > 0
        self.scaleLabel.setText("Fiziksel ölçek: Manuel · Doğrulanmadı" if entered else
                                "Fiziksel ölçek: Belirlenemedi")
        self.widthInput.setReadOnly(not editable)
        self.lengthInput.setReadOnly(not editable)
        self.undoButton.setEnabled(editable and bool(self.canvas.points))
        self.clearButton.setEnabled(editable and bool(self.canvas.points))
        self.applyButton.setEnabled(editable and len(self.canvas.points) == 4
                                    and self.widthInput.value() > 0 and self.lengthInput.value() > 0)
        corners = ("üst/uzak sol", "üst/uzak sağ", "alt/yakın sağ", "alt/yakın sol")
        self.pointInstruction.setText(
            f"{count + 1}. noktayı seçin: {corners[count]}" if count < 4 and self.has_frame else
            "Dört nokta seçildi. Ölçüleri kontrol edip kalibrasyonu uygulayın." if count == 4 else
            "İlk video karesi bekleniyor.")
        self.pointsLabel.setText("   ·   ".join(f"{i}: ({x:.1f}, {y:.1f}) px" for i, (x, y) in enumerate(self.canvas.points, 1)) or "Seçilen nokta yok.")
        self.canvas.update()

    @pyqtSlot(float, float)
    def add_point(self, x: float, y: float) -> None:
        if not self._editable() or not self.has_frame or len(self.canvas.points) >= 4:
            return
        if not (0 <= x < self.canvas.image.width() and 0 <= y < self.canvas.image.height()):
            self.set_status("Nokta video karesinin içinde olmalıdır.", True)
            return
        if (x, y) in self.canvas.points:
            self.set_status("Aynı nokta tekrar seçilemez.", True)
            return
        self._manual_geometry()
        self.canvas.points += ((x, y),)
        self._invalidate()
        self.set_status("Noktalar değişti; kalibrasyon henüz uygulanmadı.")
        self._refresh()

    @pyqtSlot()
    def undo(self) -> None:
        if self._editable() and self.canvas.points:
            self._manual_geometry()
            self.canvas.points = self.canvas.points[:-1]
            self._invalidate()
            self.set_status("Son nokta geri alındı; kalibrasyon uygulanmadı.")
            self._refresh()

    @pyqtSlot()
    def clear_points(self) -> None:
        if self._editable():
            self._manual_geometry()
            self.canvas.points = ()
            self._invalidate()
            self.set_status("Noktalar temizlendi; kalibrasyon uygulanmadı.")
            self._refresh()

    @pyqtSlot(float)
    def _measure_changed(self, value: float) -> None:
        if not self._editable():
            for widget, previous in ((self.widthInput, self._width_value), (self.lengthInput, self._length_value)):
                widget.blockSignals(True)
                widget.setValue(previous)
                widget.blockSignals(False)
            return
        self._width_value, self._length_value = self.widthInput.value(), self.lengthInput.value()
        self._invalidate()
        self.set_status("Ölçüler değişti; yeniden “Kalibrasyonu uygula” seçilmelidir.")
        self._refresh()

    @pyqtSlot()
    def apply(self) -> None:
        if not self._editable() or not self.has_frame:
            self.set_status("Kalibrasyon için yetki, video karesi ve boşta bir oturum gerekiyor.", True)
            return
        try:
            data = CalibrationData(self.video_path, self.canvas.image.width(), self.canvas.image.height(),
                                   self.canvas.points, self.widthInput.value(), self.lengthInput.value())
        except (CalibrationError, ValueError, TypeError) as error:
            self._invalidate()
            self.set_status(f"Kalibrasyon geçersiz: {error}", True)
            return
        self.data = data
        self.calibration_changed.emit(data)
        self.set_status("Kalibrasyon uygulandı. Analiz başlatılırken video ve sistem önkoşulları denetlenir.")


class FirstFramePipeline:
    """Preview session adapter. Suggestions are read only after the worker joins."""

    def __init__(self, path: str, reader_factory=VideoReader, *, weights=None) -> None:
        self.weights = weights
        self.result = None
        self.progress = (0, 0)
        self.path, self.reader_factory = path, reader_factory
        self.subject = ViolationSubject()

    def _progress(self, done, total):
        self.progress = (done, total)

    def run(self, *, should_stop):
        if self.weights is not None:
            self.result = suggest_calibration(self.path, self.weights, should_stop=should_stop,
                                              progress=self._progress, reader_factory=self.reader_factory)
            return
        reader = None
        primary = None
        try:
            if should_stop():
                return
            reader = self.reader_factory(self.path)
            frame = reader.get_frame(0)
            if not should_stop():
                yield FrameResult(0, 0.0, frame, (), ())
        except BaseException as error:
            primary = error
            raise
        finally:
            if reader is not None:
                try:
                    reader.release()
                except BaseException as error:
                    if primary is None or isinstance(primary, GeneratorExit):
                        raise
                    primary.add_note(f"First frame cleanup also failed: {error!r}")
