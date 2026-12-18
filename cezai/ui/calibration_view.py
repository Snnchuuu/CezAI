"""Interactive calibration, with all points stored in original image pixels."""

from pathlib import Path
from dataclasses import replace
from PyQt6.QtWidgets import QCheckBox, QMenu
from cezai.ui.calibration_cache import CalibrationCache
from cezai.ui.physical_scale import bounded_drag, extrapolated, project_area, GeometryPlane, extent

from PyQt6 import uic
from PyQt6.QtCore import QLocale, QPointF, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (QSizePolicy, QWidget, QComboBox, QPushButton, QDialog,
                                 QFormLayout, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout)

from cezai.core.exceptions import CalibrationError
from cezai.core.observers import ViolationSubject
from cezai.core.pipeline import FrameResult
from cezai.ui.calibration import image_rect, viewport_to_pixel
from cezai.ui.physical_scale import PhysicalReference, ReferenceCalibration, ScaleSolution, solve_scale, video_stamp, estimate_scale
from cezai.ui.radar_view import bgr_to_qimage
from cezai.vision.auto_calibration import suggest_calibration
from cezai.vision.video_reader import VideoReader


class CalibrationCanvas(QWidget):
    drag_finished = pyqtSignal()
    point_selected = pyqtSignal(float, float)
    point_moved = pyqtSignal(int, float, float)
    outside_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 200)
        self._drag = None
        self.dynamic = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = None
        self.points = ()
        self.picking = False
        self.first = None
        self.references = ()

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
            if self.dynamic:
                painter.setBrush(QColor("#67dfd3"))
                for i in range(4):
                    painter.drawEllipse((polygon[i]+polygon[(i+1)%4])/2, 6, 6)
            for index, label in enumerate(("Genişlik", "Uzunluk")):
                mid = (polygon[index] + polygon[index + 1]) / 2
                # Leave the hit target at the midpoint unobstructed.
                if self.dynamic:
                    mid += (QPointF(0, -22 if mid.y() >= 34 else 22) if index == 0
                            else QPointF(48 if mid.x() + 86 <= self.width() else -48, 0))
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

        def screen(point):
            return QPointF(left + point[0]*width/self.image.width(), top + point[1]*height/self.image.height())

        painter.setPen(QPen(QColor("#ffcb63"), 2))
        for number, ref in enumerate(self.references, 1):
            a, b = screen(ref.start), screen(ref.end)
            painter.drawLine(a, b)
            painter.drawText((a+b)/2 - QPointF(0, 5), f"R{number}")
        if self.first is not None:
            painter.drawEllipse(screen(self.first), 5, 5)

    def _handle(self, pos):
        left, top, w, h = image_rect(self.width(), self.height(), self.image.width(), self.image.height())
        poly = QPolygonF([QPointF(left+x*w/self.image.width(), top+y*h/self.image.height())
                          for x, y in self.points])
        handles = list(poly) + [(poly[i]+poly[(i+1)%4])/2 for i in range(4)]
        distance, index = min(((point-pos).manhattanLength(), i) for i, point in enumerate(handles))
        if distance <= 16:
            return index
        return 8 if poly.containsPoint(pos, Qt.FillRule.OddEvenFill) else None

    def mousePressEvent(self, event) -> None:
        if self.image is None or not self.isEnabled() or event.button() != Qt.MouseButton.LeftButton:
            return
        self._drag = None
        left, top, w, h = image_rect(self.width(), self.height(), self.image.width(), self.image.height())
        if self.dynamic and not self.picking:
            self._drag = self._handle(event.position())
            if self._drag is not None:
                self.origin = ((event.position().x()-left)*self.image.width()/w,
                               (event.position().y()-top)*self.image.height()/h)
                self.original = self.dynamic
            return
        for idx, (x, y) in enumerate(self.points):
            pos = QPointF(left + x * w / self.image.width(), top + y * h / self.image.height())
            if not self.picking and (pos - event.position()).manhattanLength() <= 14:
                self._drag = idx
                return
        point = viewport_to_pixel(event.position().x(), event.position().y(), self.width(), self.height(),
                                  self.image.width(), self.image.height())
        if point is None:
            self.outside_clicked.emit()
        else:
            self.point_selected.emit(*point)

    def mouseMoveEvent(self, event):
        if self.image is not None and self.dynamic and not self.picking:
            cursor = Qt.CursorShape
            index = self._drag if self._drag is not None else self._handle(event.position())
            shapes = (cursor.SizeFDiagCursor, cursor.SizeBDiagCursor)*2 + (
                cursor.SizeVerCursor, cursor.SizeHorCursor)*2 + (cursor.SizeAllCursor,)
            self.setCursor(shapes[index] if index is not None else cursor.ArrowCursor)
            if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
                x, y, w, h = image_rect(self.width(), self.height(), self.image.width(), self.image.height())
                self.point_moved.emit(index, (event.position().x()-x)*self.image.width()/w,
                                      (event.position().y()-y)*self.image.height()/h)
            return
        self.unsetCursor()
        if self._drag is None or self.image is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        p = viewport_to_pixel(event.position().x(), event.position().y(), self.width(), self.height(),
                              self.image.width(), self.image.height())
        if p is not None:
            self.point_moved.emit(self._drag, *p)

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self.drag_finished.emit()
        self._drag = None


class CalibrationView(QWidget):
    calibration_changed = pyqtSignal(object)  # CalibrationData or None (invalidated)

    def __init__(self, permission_check=lambda: False, parent=None) -> None:
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("calibration_view.ui")), self)
        self._permission_check = permission_check
        self._locked = False
        self.video_path = None
        self._frame_stamp = None    #added this to store the timestamp of the current frame being displayed in the calibration view. This is useful for synchronizing calibration data with specific frames in the video, especially when dealing with time-sensitive measurements or annotations.
        self.data = None
        self._width_value = self._length_value = 0.0
        self.canvas = CalibrationCanvas(self)
        self.imageLayout.addWidget(self.canvas)
        self._build_references()
        self.calibrationLayout.setStretchFactor(self.imageContainer, 1)
        self.canvas.point_moved.connect(self._drag_point)
        self.anchor = None
        self.advanced = QPushButton("Gelişmiş Kalibrasyon")
        self.advanced.setCheckable(True)
        self.keep = QCheckBox("Perspektifi koru  ⓘ")
        self.keep.setToolTip("Köşeleri yol perspektifinde tutar. Referanstan çok uzak alanlarda kayıt kapanır. Serbest düzenleme ölçüleri sıfırlar.")
        self.advanced.setToolTip("Koordinatları, fiziksel referansları ve ölçü kaynaklarını gösterir.")
        self.editButton.setToolTip("Seçili köşeye X ve Y piksel değerlerini uygular. Ölçek sıfırlanır.")
        self.pickButton.setToolTip("Gerçek uzaklığını bildiğiniz iki yol noktası seçin.")
        self.removeButton.setToolTip("Seçili mesafeyi kaldırır ve kalan referanslarla ölçüleri yeniden hesaplar.")
        self.changeButton.setToolTip("Seçili mesafenin değerini ve kaynağını düzenler.")
        self.suggestButton.setToolTip("AI önerisini yeniden hesaplar. Son uygulanan kalibrasyonu korur.")
        self.manualSource.setToolTip("Gerçek ölçü için bilinen bir mesafe girin. Tahminler yalnızca kayıtsız önizleme açar.")
        self.clearButton.setToolTip("Ekrandaki noktaları ve ölçüleri temizler. Kayıtlı kalibrasyon korunur.")
        for spin in (self.widthInput,self.lengthInput):
            spin.setSpecialValueText("Belirlenemedi")
            spin.setToolTip("Ekrandaki aktif alanın metre cinsinden ölçüsünü girin.")
        self.keep.setChecked(True)
        self.actionLayout.addWidget(self.keep)
        self.actionLayout.addWidget(self.advanced)
        self.editButton.setText("Koordinatı Uygula")
        self.suggestButton.setText("Yeniden analiz et")
        self.historyButton = QPushButton("Öneriler")
        self.suggestLayout.addWidget(self.historyButton)
        self.history = QMenu(self)
        self.historyButton.setMenu(self.history)
        self.historyButton.setToolTip("İlk AI alanını, önerilen alanı veya son uygulanan kalibrasyonu geri getirir.")
        self.advanced.toggled.connect(self._details)
        self.keep.toggled.connect(self._lock_mode)
        self._details(False)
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

    def _details(self, visible):
        for widget in (self.instructionsLabel, self.pointsLabel, self.pointIndex, self.pointX,
                       self.pointY, self.editButton, self.referenceBar, self.geometryLabel,
                       self.undoButton, self.clearButton):
            widget.setVisible(visible)
        self.manualSource.setVisible(visible and not self.solution)

    def _lock_mode(self, checked):
        if not checked:
            self.advanced.setChecked(True)
            self.last_bounds = self.canvas.dynamic
            self.canvas.dynamic = None
            self.set_status("Serbest düzenleme. Nokta değişince ölçüler sıfırlanır.")
        elif self.anchor:
            self.restore(self.anchor, self.last_bounds)
        elif self.data:
            self.restore(self.data)
        else:
            self._plane(self.automatic or self.solution)
        self._refresh()

    def _plane(self, solution=None):
        if len(self.canvas.points) != 4 or not self.keep.isChecked():
            return
        try:
            self.anchor = GeometryPlane(tuple(self.canvas.points), self.canvas.image.width(),
                                        self.canvas.image.height(), solution or ScaleSolution(
                                            self.widthInput.value() or None, self.lengthInput.value() or None,
                                            "Belirlenemedi"))
            self.canvas.dynamic = self.last_bounds = self.anchor.bounds
        except (ValueError, CalibrationError):
            self.anchor = self.canvas.dynamic = None

    def _active_scale(self, bounds):
        if isinstance(self.anchor, GeometryPlane):
            return self.anchor.active(bounds)
        w,l = extent(self.anchor)
        s = self.anchor.solution
        x,y,r,b = bounds
        return replace(s,width_m=r-x,length_m=b-y,
                       width_range=tuple(v*(r-x)/w for v in s.width_range),
                       length_range=tuple(v*(b-y)/l for v in s.length_range))

    def restore(self, ref, bounds=None):
        if isinstance(ref, GeometryPlane):
            self.anchor = ref
            self.canvas.dynamic = self.last_bounds = bounds or ref.bounds
            self.canvas.points = project_area(ref,self.canvas.dynamic)
            self._fill_dimensions(ref.active(self.canvas.dynamic))
            self._refresh()
            return
        self.anchor = ref
        self.last_bounds = bounds or ref.bounds
        self.geometryLabel.setText(f"Geometri güveni: {ref.geometry_confidence}")
        if ref.automatic:
            estimate = ref.automatic
            ranges = " · ".join(f"{name} {interval[0]:.2f}–{interval[1]:.2f} m"
                                for name, interval in (("G",estimate.width_range),("U",estimate.length_range))
                                if interval)
            self.scaleLabel.setToolTip(estimate.details+" · Referans "+ranges)
        self.confidence = ref.geometry_confidence
        self.manualSource.blockSignals(True)
        self.manualSource.setCurrentIndex(int(ref.status == "Tahmini"))
        self.manualSource.blockSignals(False)
        self.canvas.points = ref.source_points
        if ref.references and self.canvas.references != ref.references:
            self._replace_references(ref.references)
            self.anchor = ref
        self.automatic = ref.automatic
        self.canvas.dynamic = None
        area = bounds or ref.bounds or (0.,0.,ref.target_width_m,ref.target_length_m)
        if self.keep.isChecked():
            self.canvas.dynamic = area
        self.canvas.points = project_area(ref, area) if bounds or ref.bounds else ref.source_points
        self._fill_dimensions(self._active_scale(area))
        self._refresh()

    def _drag_point(self, index, x, y):
        if not self.canvas.dynamic:
            return self.move_point(index,x,y)
        if not self._editable():
            return
        try:
            bounds, projected = bounded_drag(self.anchor, self.canvas.original, index,
                                             self.canvas.origin, (x, y))
            if bounds == self.canvas.dynamic:
                return
        except ValueError as error:
            self.set_status(str(error), True)
            return
        if self.data is not None:
            self._invalidate()
        crossing = extrapolated(self.anchor, self.canvas.dynamic) != extrapolated(self.anchor, bounds)
        self.canvas.dynamic = bounds
        self.canvas.points = projected
        self._fill_dimensions(self._active_scale(bounds))
        if crossing:
            self._refresh()
        if not self.applyButton.isEnabled():
            self.set_status("Eksik ölçüyü aktif alan için girin.")
        self.last_bounds = bounds
        self._sync_coordinates()
        self.pointsLabel.setText(" · ".join(f"{x:.1f}, {y:.1f}" for x,y in projected))
        self.canvas.update()
        if extrapolated(self.anchor, bounds):
            self.set_status("Referans çok uzakta. Kayıt için bu bölgede yeni fiziksel ölçü gerekli.")
        elif self.applyButton.isEnabled():
            self.set_status("Perspektif korunuyor. Alanı uygulayın.")

    def _build_references(self):
        self.anchor = self.canvas.dynamic = None
        self.automatic = None
        self.scaleLabel.setToolTip("")
        self.solution = None
        self.confidence = "Manuel"
        self.referenceBar = QWidget()
        row = QHBoxLayout(self.referenceBar)
        row.setContentsMargins(0, 0, 0, 0)
        self.manualSource = QComboBox()
        self.manualSource.addItems(["Gerçek ölçü", "Tahmini ölçü"])
        self.manualSource.currentIndexChanged.connect(self._source_changed)
        self.measureLayout.addWidget(self.manualSource)
        self.pickButton = QPushButton("Mesafe ekle")
        self.pickButton.setCheckable(True)
        self.pickButton.toggled.connect(self._pick)
        self.referenceList = QComboBox()
        self.referenceList.setMinimumContentsLength(12)
        self.referenceList.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.changeButton = QPushButton("Düzenle")
        self.changeButton.clicked.connect(self._edit_distance)
        self.removeButton = QPushButton("Sil")
        self.removeButton.clicked.connect(self._remove_distance)
        for widget in (self.pickButton, self.referenceList, self.changeButton, self.removeButton):
            row.addWidget(widget, int(widget is self.referenceList))
        self.calibrationLayout.insertWidget(self.calibrationLayout.indexOf(self.geometryLabel)+1, self.referenceBar)
        self.scaleLabel.setWordWrap(True)

    def _source_changed(self):
        self.anchor = self.canvas.dynamic = None
        self.automatic = None
        if not self.manualSource.currentIndex() and not self.solution:
            self._fill_dimensions(None)
        self._invalidate()
        self.set_status("Ölçü kaynağı değişti. Genişlik ve uzunluğu kontrol edin.")
        self._refresh()

    def _pick(self, enabled):
        self.canvas.picking = enabled
        self.canvas.first = None
        self.pickButton.setText("Vazgeç" if enabled else "Mesafe ekle")
        if enabled:
            self._invalidate()
        self._refresh()
        if enabled:
            self.set_status("Dörtgen içinde, aynı yol düzleminde iki nokta seçin. Mesafeler manuel alanların yerini alır.")

    def _edit_distance(self):
        index = self.referenceList.currentIndex()
        if self._editable() and index >= 0:
            ref = self.canvas.references[index]
            self._distance_dialog(ref.start, ref.end, index)

    def _distance_dialog(self, a, b, index=None):
        original = self.canvas.references
        video = self.video_path
        dialog = QDialog(self)
        dialog.setWindowTitle("Yol düzleminde mesafe")
        form = QFormLayout(dialog)
        distance = QDoubleSpinBox()
        distance.setLocale(self.widthInput.locale())
        distance.setDecimals(4)
        distance.setRange(0, 100000)
        distance.setSpecialValueText("Mesafeyi girin")
        source = QComboBox()
        source.addItems(["Tahmin", "Şerit standardı varsayımı", "Çizgi standardı varsayımı", "Gerçek yol ölçümü"])
        if index is not None:
            distance.setValue(original[index].distance_m)
            source.setCurrentText(original[index].source)
        form.addRow("Mesafe (m)", distance)
        form.addRow("Kaynak", source)
        buttons = QDialogButtonBox()
        buttons.addButton("Kaydet", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("İptal", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        accepted = dialog.exec()
        dialog.deleteLater()
        if not accepted or not self._editable() or self.video_path != video or original is not self.canvas.references:
            return
        try:
            ref = PhysicalReference(a, b, distance.value(), source.currentText(), source.currentIndex() == 3)
            refs = list(original)
            if index is None:
                refs.append(ref)
            else:
                refs[index] = ref
            self._replace_references(tuple(refs))
        except (CalibrationError, ValueError) as error:
            self.set_status(str(error), True)

    def _remove_distance(self):
        index = self.referenceList.currentIndex()
        refs = self.canvas.references
        if self._editable() and index >= 0:
            try:
                self._replace_references(refs[:index]+refs[index+1:])
            except (ValueError, CalibrationError) as error:
                self.set_status(str(error), True)

    def _replace_references(self, refs):
        problem = None
        try:
            result = solve_scale(self.canvas.points, refs) if refs else None
        except (CalibrationError, ValueError) as error:
            # Keep rejected inputs editable, never keep an earlier accepted solution active.
            problem = str(error)
            result = ScaleSolution(None, None, "Çelişkili")
        self._invalidate()
        self.canvas.references = refs
        self.anchor = self.canvas.dynamic = None
        self.automatic = None
        self.solution = result
        self.referenceList.clear()
        for i, r in enumerate(refs):
            error = f" · fark {result.residuals[i]:+.4f} m" if result.residuals else ""
            self.referenceList.addItem(f"R{i+1} · {r.distance_m:.4f} m · {r.source}{error}")
            self.referenceList.setItemData(i, f"{r.start} → {r.end} px", Qt.ItemDataRole.ToolTipRole)
        if refs:
            self.referenceList.setCurrentIndex(len(refs)-1)
        self._fill_dimensions(result)
        self._plane(result)
        self._refresh()
        if problem:
            self.set_status(problem, True)
        elif not result or result.status == "Belirlenemedi":
            missing = ("Uzunluk" if result and result.width_m else
                       "Genişlik" if result and result.length_m else "İki yön")
            self.set_status(missing + " için ek yol referansı gerekiyor. Manuel giriş için tüm mesafeleri silin.")
        elif result.status == "Çelişkili":
            ids = [f"R{i+1}" for i, r in enumerate(refs)
                   if result.residuals and abs(result.residuals[i]) > .05*r.distance_m]
            self.set_status("Uyumsuz veya kararsız referanslar. " + ", ".join(ids or
                            [f"R{i+1}" for i in range(len(refs))]), True)
        else:
            self.set_status("Ölçek mesafelerden hesaplandı. Yolun düz ve dörtgenin gerçekte dikdörtgen olduğunu kontrol edin.")

    def _fill_dimensions(self, result):
        if result:
            ranges = " · ".join(f"{name} {v[0]:.2f}–{v[1]:.2f} m" for name,v in
                                (("G",result.width_range),("U",result.length_range)) if v)
            self.scaleLabel.setToolTip(result.details+" "+ranges)
        for spin, value in ((self.widthInput, result.width_m if result else None),
                            (self.lengthInput, result.length_m if result else None)):
            spin.blockSignals(True)
            spin.setValue(value or 0)
            spin.blockSignals(False)
        self._width_value, self._length_value = self.widthInput.value(), self.lengthInput.value()

    def _reset_references(self):
        self.pickButton.setChecked(False)
        self.canvas.references = ()
        self.referenceList.clear()
        self.anchor = self.canvas.dynamic = None
        self.automatic = None
        self.scaleLabel.setToolTip("")
        self.solution = None
        self._fill_dimensions(None)

    def set_suggesting(self, active):
        self.suggestProgress.setVisible(active)
        self.cancelButton.setVisible(active)
        self.cancelButton.setEnabled(active)
        if active:
            self.suggestProgress.setRange(0, 0)

    def _manual_geometry(self):
        self.confidence = "Manuel"
        self._reset_references()
        self.geometryLabel.setText("Geometri güveni: Manuel seçim · Otomatik değerlendirme yok.")

    def show_suggestion(self, result):
        if not self._editable() or not self.has_frame:
            return
        if not result.points:
            self.set_status(f"Geometri güveni: {result.confidence} · {result.reason} Seçim korundu.", True)
            return
        self._invalidate()
        self._reset_references()
        self.confidence = result.confidence
        self.canvas.points = result.points
        self.pointIndex.setCurrentIndex(0)
        self.geometryLabel.setText(f"Geometri güveni: {result.confidence} · {result.reason}")
        estimate = result.scale_estimate
        if estimate:
            self.manualSource.setCurrentIndex(1)
            self.automatic = estimate
            self._fill_dimensions(estimate)
            ranges = " · ".join(f"{axis} {lo:.2f}–{hi:.2f} m" for axis, bounds in
                                (("G", estimate.width_range), ("U", estimate.length_range))
                                if bounds for lo, hi in [bounds])
            self.scaleLabel.setToolTip(estimate.details+" · "+ranges)
            self.set_status("Öneri hazır. Tahmin belirsizliği yüksek." if ranges else "Fiziksel ölçek belirlenemedi.")
            if estimate.status == "Tahmini" and self.keep.isChecked():
                ref = ReferenceCalibration(self.video_path, self.canvas.image.width(), self.canvas.image.height(),
                                           result.points, estimate.width_m, estimate.length_m,
                                           geometry_confidence=result.confidence, automatic=estimate)
                self.restore(ref)
        else:
            self.set_status("Geometri önerildi. Gerçek ölçüleri girin veya mesafe ekleyin.")
        if not self.anchor:
            self._plane(estimate)
            if estimate and estimate.status != "Çelişkili":
                self.set_status("Alanı düzenleyebilir, eksik ölçüyü aktif alan için girebilirsiniz.")
        self._refresh()

    def _sync_coordinates(self):
        index = self.pointIndex.currentIndex()
        if not self.has_frame or not 0 <= index < len(self.canvas.points):
            self.pointX.setValue(0)
            self.pointY.setValue(0)
            return
        x, y = self.canvas.points[index]
        for spin, value, limit in ((self.pointX, x, self.canvas.image.width()),
                                   (self.pointY, y, self.canvas.image.height())):
            spin.setMaximum(limit - .0001)
            spin.setValue(value)

    def _edit_point(self):
        edit = self.pointIndex.currentIndex(), self.pointX.value(), self.pointY.value()
        if self.canvas.dynamic:
            self.keep.setChecked(False)
        self.move_point(*edit)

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
        self._plane()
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
        self.manualSource.setCurrentIndex(0)
        self._invalidate()
        self.sourceLabel.setText(Path(path).name if path else "Önce radar ekranındaki “Video seç” düğmesini kullanın.")
        self.set_status("Kalibrasyon uygulanmadı. Yol ölçüleri kullanıcı tarafından girilmelidir.")
        self._refresh()

    def set_frame(self, path: str, frame) -> None:
        if self.video_path != str(Path(path).resolve()):
            return  # Never apply a late preview from another video.
        self._frame_stamp = video_stamp(self.video_path)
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
        style = "color: #ff8798;" if error else "color: #8fb8e8;"
        if self.calibrationStatus.styleSheet() != style:
            self.calibrationStatus.setStyleSheet(style)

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
        solved = self.solution is not None
        status = self.solution.status if solved else (
            ("Tahmini" if self.manualSource.currentIndex() else "Gerçek ölçü girişi") if entered else "Belirlenemedi")
        if isinstance(self.anchor, GeometryPlane) and self.anchor.solution.status == "Çelişkili":
            status = "Çelişkili"
        elif not entered and bool(self.widthInput.value()) != bool(self.lengthInput.value()):
            status = "Kısmi"
        if self.automatic:
            status = self.automatic.status
            if bool(self.automatic.width_m) != bool(self.automatic.length_m):
                status = "Kısmi tahmin"
        if entered and self.anchor and self.canvas.dynamic and extrapolated(self.anchor, self.canvas.dynamic):
            status = "Tahmini · Referans dışında"
        self.scaleLabel.setText("Fiziksel ölçek: " + (self.data.status if self.data else status))
        self.referenceBar.setEnabled(editable and count == 4)
        for button in (self.changeButton, self.removeButton):
            button.setEnabled(solved and not self.canvas.picking)
        self.manualSource.setVisible(self.advanced.isChecked() and not solved)
        self.keep.setEnabled(editable)
        self.canvas.setToolTip("Köşe ve kenarlardan boyutlandırın, içeriden taşıyın." if self.canvas.dynamic else "Ölçek belirlenene kadar köşeler serbesttir.")
        self.historyButton.setEnabled(editable)
        self.manualSource.setEnabled(editable and not solved)
        self.widthInput.setReadOnly(not editable or bool(solved and
                                    (self.solution.width_m or self.solution.status == "Çelişkili")))
        self.lengthInput.setReadOnly(not editable or bool(solved and
                                     (self.solution.length_m or self.solution.status == "Çelişkili")))
        self.applyButton.setToolTip("Aktif alanı radar için onaylar." if entered else
                                    "Önce aktif alanın genişliğini ve uzunluğunu tamamlayın.")
        self.undoButton.setEnabled(editable and bool(self.canvas.points))
        self.clearButton.setEnabled(editable and bool(self.canvas.points))
        self.applyButton.setEnabled(editable and status != "Çelişkili" and len(self.canvas.points) == 4 and not self.canvas.picking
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
        if self.canvas.picking and self._editable() and self.has_frame:
            if self.canvas.first is None:
                self.canvas.first = (x, y)
                self.canvas.update()
                self.set_status("İkinci yol noktasını seçin.")
            else:
                first = self.canvas.first
                self.pickButton.setChecked(False)
                self._distance_dialog(first, (x, y))
            return
        if not self._editable() or not self.has_frame or len(self.canvas.points) >= 4:
            return
        if not (0 <= x < self.canvas.image.width() and 0 <= y < self.canvas.image.height()):
            self.set_status("Nokta video karesinin içinde olmalıdır.", True)
            return
        if (x, y) in self.canvas.points:
            self.set_status("Aynı nokta tekrar seçilemez.", True)
            return
        self.canvas.points += ((x, y),)
        self._plane()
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
        if not self._editable() or (self.solution and self.sender().isReadOnly()):
            for widget, previous in ((self.widthInput, self._width_value), (self.lengthInput, self._length_value)):
                widget.blockSignals(True)
                widget.setValue(previous)
                widget.blockSignals(False)
            return
        if isinstance(self.anchor, GeometryPlane) and self.canvas.dynamic:
            x,y,r,b = self.canvas.dynamic
            old = self.anchor.solution
            if self.sender() is self.widthInput:
                new = replace(old, width_m=value/(r-x) if value else None, width_range=())
            else:
                new = replace(old, length_m=value/(b-y) if value else None, length_range=())
            if old.details:
                prefix = "Aktif alan için manuel düzeltme · "
                new = replace(new, details=prefix+old.details.removeprefix(prefix))
            self.anchor = replace(self.anchor, solution=new)
            self.scaleLabel.setToolTip(new.details)
        else:
            self.anchor = self.canvas.dynamic = None
            self._plane()
            self.scaleLabel.setToolTip("")
        self.automatic = None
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
            result = self.solution
            if self.canvas.picking or (result and result.status == "Çelişkili"):
                raise ValueError("Önce yol referanslarını tamamlayın.")
            if isinstance(self.anchor, GeometryPlane):
                area = self.canvas.dynamic or self.last_bounds
                if self.canvas.references and result and result.status == "Belirlenemedi":
                    refs = list(self.canvas.references)
                    q = self.anchor.source_points
                    for axis, (known, value) in enumerate(((result.width_m, self.anchor.solution.width_m),
                                                           (result.length_m, self.anchor.solution.length_m))):
                        if not known and value:
                            refs.append(PhysicalReference(q[axis],q[axis+1],value,"Manuel tahmin"))
                    result = solve_scale(q,refs)
                    if result.status != "Tahmini":
                        raise ValueError("Fiziksel referanslar tamamlanmadı.")
                    self.canvas.references = tuple(refs)
                    self._replace_references(self.canvas.references)
                    self._plane(result)
                if self.canvas.references and result and result.status in ("Doğrulanmış","Tahmini"):
                    data = ReferenceCalibration(self.video_path,self.anchor.frame_width,self.anchor.frame_height,
                        self.anchor.source_points,result.width_m,result.length_m,self.canvas.references,
                        self.confidence,bounds=tuple(a*m for a,m in zip(area,(result.width_m,result.length_m)*2)))
                else:
                    data = self.anchor.complete(self.video_path,self.confidence,area,bool(self.manualSource.currentIndex()))
            elif self.anchor:
                data = replace(self.anchor, bounds=self.canvas.dynamic or self.last_bounds or ())
            else:
                data = ReferenceCalibration(
                    self.video_path, self.canvas.image.width(), self.canvas.image.height(), self.canvas.points,
                    result.width_m if result else self.widthInput.value(),
                    result.length_m if result else self.lengthInput.value(), self.canvas.references,
                    self.confidence, not result and bool(self.manualSource.currentIndex()), self.automatic)
        except (CalibrationError, ValueError, TypeError) as error:
            self._invalidate()
            self.set_status(f"Kalibrasyon geçersiz: {error}", True)
            return
        if data.stamp != self._frame_stamp:
            self._invalidate()
            self.set_status("Video değişmiş. Yeniden seçin.", True)
            return
        self.data = data
        if self.keep.isChecked():
            self.restore(data)
        self.calibration_changed.emit(data)
        self._refresh()
        self.set_status("Kalibrasyon uygulandı. " + ("Tahmini önizleme · Kayıt kapalı."
                        if data.status == "Tahmini" else "Referans kabul edildi. Ölçüler kullanıcı beyanına dayanır."))


class FirstFramePipeline:
    """Preview session adapter. Suggestions are read only after the worker joins."""

    def __init__(self, path: str, reader_factory=VideoReader, *, weights=None) -> None:
        self.prepare = self.cached = self.force = False
        self.cache = None
        self.weights = weights
        self.result = None
        self.progress = (0, 0)
        self.path, self.reader_factory = path, reader_factory
        self.subject = ViolationSubject()

    def _progress(self, done, total):
        self.progress = (done, total)

    def run(self, *, should_stop):
        if self.prepare:
            initial_stamp = video_stamp(self.path)
            with self.reader_factory(self.path) as reader:
                yield FrameResult(0, 0., reader.get_frame(0), (), ())
                try:
                    self.cache = CalibrationCache(self.path, self.weights, reader, should_stop)
                except InterruptedError:
                    return
                except OSError:
                    self.cache = None
                if initial_stamp != video_stamp(self.path):
                    raise ValueError("Hazırlık sırasında video değişti.")
                if self.cache and self.cache.read() and not self.force:
                    self.cached = True
                    self.result = self.cache.ai
                    return
        if self.weights is not None:
            self.result = suggest_calibration(self.path, self.weights, should_stop=should_stop,
                                              progress=self._progress, reader_factory=self.reader_factory,
                                              scale_callback=estimate_scale)
            if self.prepare and initial_stamp != video_stamp(self.path):
                raise ValueError("Analiz sırasında video değişti.")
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
