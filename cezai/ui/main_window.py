"""Radar shell and signal-slot wiring, independent from Designer XML layout."""

from collections.abc import Callable
from pathlib import Path
import traceback
import logging

from PyQt6 import uic
from PyQt6.QtCore import QSize, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QButtonGroup, QFileDialog, QLabel, QMainWindow, QVBoxLayout, QWidget,
)

from cezai.ui.radar_view import RadarView
from cezai.ui.theme import STYLESHEET
from cezai.ui.icons import navigation_icon
from cezai.ui.workers import VideoSession, WorkerError
from cezai.ui.auth import AuthService, AuthStorageError, SessionExpiredError, UserIdentity, require_permission
from cezai.core.exceptions import CalibrationError
from cezai.ui.physical_scale import extent, GeometryPlane
from dataclasses import replace
from cezai.ui.calibration_view import CalibrationView, FirstFramePipeline
from cezai.ui.admin_service import AdminService
from cezai.ui.admin_view import AdminView
from cezai.ui.analysis import EvidenceStore, ModelResources, PROJECT_ROOT, RealAnalysisService
from cezai.ui.archive import ArchiveService
from cezai.ui.archive_view import ArchiveView
from cezai.ui.reporting import ReportService
from cezai.ui.report_view import ReportView


class MainWindow(QMainWindow):
    logout_requested = pyqtSignal()

    def __init__(self, *, analysis_factory: Callable | None = None,
                 identity: UserIdentity | None = None,
                 preview_pipeline_factory: Callable = FirstFramePipeline,
                 auth_service: AuthService | None = None,
                 real_analysis_service=None) -> None:
        super().__init__()
        uic.loadUi(str(Path(__file__).with_name("main_window.ui")), self)
        self.radar = RadarView(self)
        self.pages.addWidget(self.radar)
        self._estimated = False
        self.calibration_data = None
        self.calibration_view = CalibrationView(self._can_calibrate, self)
        self.pages.addWidget(self.calibration_view)
        self.calibration_view.calibration_changed.connect(self._calibration_changed)
        self._placeholder = QWidget()
        layout = QVBoxLayout(self._placeholder)
        layout.addStretch()
        self.placeholderTitle = QLabel()
        self.placeholderTitle.setObjectName("placeholderTitle")
        self.placeholderTitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.placeholderTitle)
        description = QLabel("Bu bölüm kullanılamıyor. Ana menüden bir ekran seçin.")
        description.setObjectName("placeholderDescription")
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)
        layout.addStretch()
        self.pages.addWidget(self._placeholder)
        self._navigation = QButtonGroup(self)
        for button, title in (
            (self.radarNav, "Radar kontrol paneli"), (self.calibrationNav, "Kalibrasyon"),
            (self.archiveNav, "İhlal arşivi"), (self.reportsNav, "Raporlar"),
            (self.adminNav, "Yönetim"),
        ):
            self._navigation.addButton(button)
            button.setProperty("nav", True)
            button.clicked.connect(lambda checked=False, target=title: self._navigate(target))
        self.radarNav.setChecked(True)
        self._state = "idle"
        self._closing = False
        self._logging_out = False
        self._identity = identity
        self._auth_service = auth_service
        self.logout_notice = ""
        self.last_error: WorkerError | None = None
        self._video_path: str | None = None
        # Real integration must provide genuine video identity/calibration itself.
        self._analysis_factory = analysis_factory
        self.analysis_service = (real_analysis_service if real_analysis_service is not None else
                                 # Enable late-plate backfill in the live UI so approaching vehicles update DB records.
                                 RealAnalysisService(auth_service, backfill_late_plate=True) if auth_service is not None else None)
        self.session = VideoSession()
        self.preview_session = VideoSession()
        self._preview_pipeline_factory = preview_pipeline_factory
        self._preview_video_path = None
        self._cache = self._pending_video = self._proposal = None
        self._request = 0
        self.calibration_view.canvas.drag_finished.connect(self._save_draft)
        for label, mode in (("AI önerisine dön","ai"), ("Optimal alana dön","optimal"),
                            ("Son uygulananı yükle","user")):
            self.calibration_view.history.addAction(label, lambda checked=False, m=mode: self._restore_choice(m))
        self._suggestion_job = None
        self._suggestion_timer = QTimer(self)
        self._suggestion_timer.setInterval(120)
        self._suggestion_timer.timeout.connect(self._suggestion_progress)
        self.calibration_view.suggestButton.clicked.connect(self._start_suggestion)
        self.calibration_view.cancelButton.clicked.connect(self.stop_processing)
        self.preview_session.frame_ready.connect(self._on_preview_frame)
        self.preview_session.error.connect(self._on_preview_error)
        self.preview_session.finished.connect(self._on_preview_finished)
        self.session.started.connect(self._on_started)
        self.session.frame_ready.connect(self._on_frame)
        self.session.violation_detected.connect(self._on_violation)
        self.session.error.connect(self._on_error)
        self.session.finished.connect(self._on_finished)
        self.radar.selectButton.clicked.connect(self.select_video)
        self.radar.startButton.clicked.connect(self.start_processing)
        self.radar.stopButton.clicked.connect(self.stop_processing)
        self.logoutButton.clicked.connect(self.logout)
        role_name = {"admin": "Yönetici", "operator": "Operatör"}.get(
            identity.role if identity else "", "Yetkisiz")
        self.sessionInfo.setTextFormat(Qt.TextFormat.PlainText)
        self.sessionInfo.setText(f"{identity.username} · {role_name}" if identity else "Oturum açılmadı")
        self.adminNav.setEnabled(bool(identity and identity.can("settings")))
        self.adminNav.setToolTip("Yalnızca yönetici erişebilir.")
        for button, name in ((self.radarNav, "radar"), (self.calibrationNav, "calibration"),
                             (self.archiveNav, "archive"), (self.reportsNav, "reports"),
                             (self.adminNav, "settings" if identity and identity.can("settings") else "lock"),
                             (self.logoutButton, "logout")):
            button.setIcon(navigation_icon(name))
            button.setIconSize(QSize(20, 20))
        self.sessionInfo.setProperty("userRole", identity.role if identity else "unknown")
        self.sessionInfo.setWordWrap(True)
        self.sessionInfo.setMinimumWidth(200)
        self.sessionInfo.setMaximumWidth(320)
        self.admin_service = AdminService(auth_service) if auth_service is not None else None
        self.admin_view = AdminView(self.admin_service, lambda: self._identity, self)
        self.pages.addWidget(self.admin_view)
        self.admin_view.session_invalidated.connect(self._expire_session)
        evidence_root = self.analysis_service.evidence_root if self.analysis_service is not None else PROJECT_ROOT / "evidence"
        self.archive_view = ArchiveView(ArchiveService(auth_service, EvidenceStore(evidence_root)) if auth_service is not None else None,
                                        lambda: self._identity, EvidenceStore(evidence_root), self)
        self.pages.addWidget(self.archive_view)
        self.archive_view.busy_changed.connect(self._archive_busy_changed)
        self.archive_view.session_invalidated.connect(self._expire_session)
        self.report_view = ReportView(ReportService(auth_service, EvidenceStore(evidence_root))
                                      if auth_service is not None else None, lambda: self._identity, self)
        self.pages.addWidget(self.report_view)
        self.report_view.busy_changed.connect(self._archive_busy_changed)
        self.report_view.session_invalidated.connect(self._expire_session)
        self.archive_view.archive_changed.connect(self._archive_changed)
        self._help_text()
        self._auth_timer = QTimer(self)
        self._auth_timer.setInterval(1000)
        self._auth_timer.timeout.connect(self._revalidate_session)
        if auth_service is not None:
            self._auth_timer.start()
        self.setStyleSheet(STYLESHEET)
        self._initialize_radar()

    def _archive_changed(self):
        self.report_view.clear()
        self.radar.violationTable.setRowCount(0)
        self.radar.violationCount.setText('0')
        self.radar._violation_count = 0
        self.radar.set_alarm(False, '● Arşiv güncellendi · Eski bildirimler temizlendi')
        if not self.report_view.busy:
            self.report_view.reload()

    def _help_text(self):
        radar, admin = self.radar, self.admin_view
        archive, report = self.archive_view, self.report_view
        for widget, message in (
            (self.calibrationNav, "Seçili videonun ölçüm alanını ve fiziksel ölçülerini kontrol edin."),
            (self.logoutButton, "Çalışan işlemleri durdurur ve oturumu kapatır."),
            (radar.selectButton, "Videoyu açar ve kayıtlı kalibrasyonu yükler veya hazırlığı başlatır."),
            (radar.showROI, "Ölçüm alanının sınırını görüntüde gösterir."),
            (radar.onlyROI, "Yalnız alan içindeki araçları gösterir. Takip ve kayıt kuralları değişmez."),
            (radar.stopButton, "Çalışan radar analizini güvenli biçimde durdurur."),
            (admin.tiersTitle, "Hız aşım oranına göre tutar ve puan belirler. Dahil seçilirse eşik değeri de kademeye girer."),
            (admin.resetPassword, "Seçili hesabın parolasını değiştirir. Açık oturumlar kapanır."),
            (admin.saveSettings, "Hız limitlerini ve ceza kademelerini sonraki analizler için kaydeder."),
            (admin.reloadSettings, "Kaydedilen ayarları getirir. Kaydedilmemiş değişiklikler kaybolur."),
            (archive.deleteSelected, "Seçili ihlalleri ve ilgili kanıtları onaydan sonra kaldırır."),
            (archive.clearArchive, "Filtre dışında kalanlar dahil tüm arşivi iki onaydan sonra temizler."),
            (archive.enlargeButton, "Seçili kaydın kanıt görüntüsünü büyütür."),
            (report.pdfButton, "Filtrelere uygun ihlalleri PDF olarak dışa aktarır."),
            (report.excelButton, "Filtrelere uygun ihlalleri Excel olarak dışa aktarır."),
            (report.cancelButton, "Devam eden rapor işlemini iptal eder."),
        ):
            widget.setToolTip(message)
        for widget in (admin.tiersTitle, radar.onlyROI):
            widget.setText(widget.text()+"  ⓘ")
        menu = self.calibration_view.history
        menu.setToolTipsVisible(True)
        for action, tip in zip(menu.actions(), ("İlk otomatik dörtgeni yükler.",
                "İz sürekliliği ve perspektife göre seçilen alanı getirir.",
                "Bu video için son uygulanan ölçüleri geri getirir.")):
            action.setToolTip(tip)

    @property
    def state(self) -> str:
        return self._state

    def authorize_action(self, permission: str) -> bool:
        """Shared guard for screen and operation entry points, not just buttons."""
        try:
            require_permission(self._identity, permission)
            if self._auth_service is not None:
                self._auth_service.validate_session(self._identity, permission)
        except (SessionExpiredError, AuthStorageError) as error:
            self._expire_session(str(error))
            return False
        except PermissionError as error:
            self._set_state("error", "● " + str(error))
            return False
        return True

    @pyqtSlot(str)
    def _expire_session(self, message: str) -> None:
        if not self._logging_out:
            self.logout_notice = message
            self.logout()

    @pyqtSlot()
    def _revalidate_session(self) -> None:
        if self._identity is None or self._logging_out or self._closing:
            return
        try:
            self._auth_service.validate_session(self._identity, "radar")
        except (PermissionError, AuthStorageError) as error:
            self._expire_session(str(error))

    def _navigate(self, title: str) -> None:
        permission = {"Radar kontrol paneli": "radar", "Kalibrasyon": "calibration",
                      "İhlal arşivi": "violations", "Raporlar": "reports", "Yönetim": "settings"}.get(title)
        if permission is None or not self.authorize_action(permission):
            return
        radar = title == "Radar kontrol paneli"
        calibration = title == "Kalibrasyon"
        administration = title == "Yönetim"
        archive = title == "İhlal arşivi"
        reports = title == "Raporlar"
        self.pages.setCurrentWidget(self.radar if radar else self.calibration_view if calibration else
                                    self.admin_view if administration else self.archive_view if archive else
                                    self.report_view if reports else self._placeholder)
        self.pageTitle.setText(title)
        self.subtitle.setText("Araç gözlemleri ve hız ihlali bildirimleri" if radar else
                              "Dört nokta ve gerçek yol ölçüleriyle perspektif kalibrasyonu" if calibration else
                              "Sistem ayarları ve kullanıcı yönetimi" if administration else
                              "Kayıtlı ihlaller, filtreler ve kanıt görüntüleri" if archive else
                              "Filtreli PDF ve Excel · Eğitim amaçlı simülasyon çıktıları" if reports else "Ekran kullanılamıyor")
        self.placeholderTitle.setText(title)
        if calibration:
            self._load_calibration_frame()
        elif administration:
            self.admin_view.reload()
        elif archive:
            self.archive_view.reload()
        elif reports:
            self.report_view.reload()

    @pyqtSlot(bool)
    def _archive_busy_changed(self, busy):
        if not busy:
            if self._logging_out:
                QTimer.singleShot(0, self._complete_logout)
            elif self._closing:
                QTimer.singleShot(0, self.close)

    def _can_calibrate(self) -> bool:
        identity = getattr(self, "_identity", None)
        session, preview = getattr(self, "session", None), getattr(self, "preview_session", None)
        permitted = bool(identity and identity.can("calibration")
                    and not (session and session.is_running) and not (preview and preview.is_running)
                    and not getattr(self, "_closing", False) and not getattr(self, "_logging_out", False))
        auth = getattr(self, "_auth_service", None)
        if permitted and auth is not None:
            try:
                auth.validate_session(identity, "calibration")
            except (PermissionError, AuthStorageError):
                return False
        return permitted

    @pyqtSlot(object)
    def _calibration_changed(self, data) -> None:
        self.calibration_data = data
        if data and self._cache:
            self._cache.draft = None
            self._cache.user = data
            self._save_cache()
        self._estimated = getattr(data, "status", None) == "Tahmini"
        if hasattr(self, "radar"):
            self.radar.reset()
            self.radar.estimated = self._estimated
            self.radar.modeBanner.setText(
                "TAHMİNİ HIZ ÖNİZLEMESİ · İhlal, ceza ve kanıt kaydı oluşturulmaz."
                if self._estimated else "GERÇEK ANALİZ · Fiziksel ölçüleri ve kalibrasyonu kontrol edin.")
            self.radar.startButton.setText("Tahmini önizleme" if self._estimated else "Analizi başlat")
        self._refresh_controls()

    def _save_draft(self):
        v = self.calibration_view
        if (self._cache and isinstance(v.anchor, GeometryPlane) and v.canvas.dynamic
                and not v.canvas.references and not v.data):
            self._cache.draft = replace(v.anchor, bounds=v.canvas.dynamic)
            self._save_cache()

    def _save_cache(self):
        try:
            self._cache.save()
        except (OSError, ValueError, TypeError):
            logging.exception("Kalibrasyon saklanamadı")
            self.footerStatus.setText("Kalibrasyon yerel belleğe yazılamadı.")

    def _restore_choice(self, mode):
        view = self.calibration_view
        if not self._can_calibrate() or not view.has_frame:
            return
        if mode == "user":
            if not self._cache or not self._cache.user:
                view.set_status("Kayıtlı kullanıcı kalibrasyonu yok.")
                return
            view._invalidate()
            view._reset_references()
            view.keep.setChecked(True)
            view.restore(self._cache.user)
            view.set_status("Son kalibrasyon yüklendi. Kontrol edip uygulayın.")
        elif self._proposal:
            view.keep.setChecked(True)
            try:
                view.show_suggestion(self._proposal)
            except (ValueError, ArithmeticError, CalibrationError) as error:
                view.set_status(f"Öneri kullanılamadı. {error}", True)
                return
            if mode == "optimal" and view.anchor and self._proposal.optimal:
                ref = view.anchor
                try:
                    view.restore(ref, tuple(a*b for a,b in zip(self._proposal.optimal,
                                 extent(ref)*2)))
                except ValueError:
                    view.restore(ref)
                    view.set_status("Önerilen alan geçersiz. Başlangıç alanı korundu.")
            if self._proposal.metrics:
                base, best = self._proposal.metrics
                why = ("Perspektif hassasiyeti ve iz desteği iyileşti." if best[0] > base[0]
                       else "Daha iyi iz desteği bulunamadı. İlk alan korundu.")
                view.geometryLabel.setToolTip(f"{why} İz ve perspektif puanı {base[0]:.2f} → {best[0]:.2f}")

    def _start_suggestion(self, checked=False, *, automatic=False):
        view = self.calibration_view
        if not self._can_calibrate():
            view.set_status("Geometri önerisi için yetkili ve boşta bir oturum gerekiyor.", True)
            return
        if not view.has_frame and not automatic:
            view.set_status("İlk video karesi henüz hazır değil.", True)
            return
        if self._video_path is None or view.video_path != str(Path(self._video_path).resolve()):
            view.set_status("Kalibrasyon seçili video ile eşleşmiyor. Videoyu yeniden seçin.", True)
            return
        self._video_path = view.video_path
        job = FirstFramePipeline(self._video_path, weights=ModelResources().vehicle_weights)
        job.prepare = automatic
        job.force = not automatic
        job.request = self._request
        self._preview_video_path = self._video_path
        self._suggestion_job = job
        try:
            self.preview_session.start(lambda: job)
        except Exception as error:
            self._suggestion_job = None
            view.set_status(f"Öneri başlatılamadı: {error}", True)
            return
        view.set_suggesting(True)
        self._suggestion_timer.start()
        view.set_status("Araç izleri ve yol çizgileri inceleniyor…")
        self._set_state("preview_loading", "● Kalibrasyon hazırlanıyor…")

    def _suggestion_progress(self):
        if self._suggestion_job is not None:
            done, total = self._suggestion_job.progress
            bar = self.calibration_view.suggestProgress
            bar.setRange(0, total)
            bar.setValue(done)
            bar.setFormat("%v / %m kare")

    def _load_calibration_frame(self) -> None:
        if self._video_path is None:
            self.calibration_view.set_status("Önce radar ekranından video seçin.")
            return
        if self.calibration_view.has_frame or self._suggestion_job:
            return
        if not self._can_calibrate():
            self.calibration_view.set_status("Aktif işlem sırasında kalibrasyon değiştirilemez.")
            return
        self._preview_video_path = self._video_path
        path = self._video_path
        try:
            self.preview_session.start(lambda: self._preview_pipeline_factory(path))
            self.calibration_view.set_status("İlk video karesi arka planda okunuyor…")
            self._set_state("preview_loading", "● Kalibrasyon önizlemesi hazırlanıyor…")
        except Exception as error:
            self._on_preview_error(WorkerError(str(error), type(error).__name__, traceback.format_exc()))

    @pyqtSlot(object)
    def _on_preview_frame(self, result) -> None:
        if self._video_path != self._preview_video_path or self._logging_out or self._closing:
            return
        try:
            self.calibration_view.set_frame(self._preview_video_path, result.frame)
        except Exception as error:
            self._on_preview_error(WorkerError(str(error), type(error).__name__, traceback.format_exc()))

    @pyqtSlot(object)
    def _on_preview_error(self, error: WorkerError) -> None:
        self.last_error = error
        prefix = "Öneri başarısız. Seçim korundu. " if self._suggestion_job else "Video önizlemesi açılamadı: "
        self.calibration_view.set_status(prefix + error.message, True)
        self._set_state("error", "● " + prefix + error.message)
        self.footerStatus.setToolTip(error.details)

    @pyqtSlot(str)
    def _on_preview_finished(self, outcome: str) -> None:
        job, self._suggestion_job = self._suggestion_job, None
        if job is not None:
            self._suggestion_timer.stop()
            view = self.calibration_view
            view.set_suggesting(False)
            if self._pending_video and not self._closing and not self._logging_out:
                path, self._pending_video = self._pending_video, None
                self._set_state("idle", "Kalibrasyon hazırlanıyor.")
                self._open_video(path)
                return
            if outcome == "error":
                self._refresh_controls()
            elif (outcome == "completed" and self._state == "preview_loading"
                  and job.request == self._request and job.path == self._video_path == view.video_path
                  and job.result is not None and self._can_calibrate()):
                self._set_state("idle", "● Geometri değerlendirmesi tamamlandı.")
                if job.cache and job.cache.stamp != view._frame_stamp:
                    view.set_status("Video değişti. Yeniden seçin.", True)
                    return
                self._proposal = job.result
                if job.prepare:
                    self._cache = job.cache
                if self._cache and not job.cached:
                    self._cache.ai = job.result
                    self._save_cache()
                self._restore_choice("user" if self._cache and self._cache.user else "optimal")
                if job.cached and self._cache.draft:
                    draft = self._cache.draft
                    view._reset_references()
                    view.manualSource.setCurrentIndex(1)
                    view.restore(draft)
                    view.set_status("Alan taslağı yüklendi. Ölçüler aktif alan içindir.")
                self.footerStatus.setText("Kayıtlı kalibrasyon yüklendi." if job.cached else
                                          "Kalibrasyon önerisi hazır." if job.result.points else job.result.reason)
                if self._cache and self._cache.warning:
                    view.set_status(self._cache.warning, True)
            else:
                self._set_state("idle", "● Kalibrasyon hazırlığı iptal edildi.")
                view.set_status("Öneri uygulanmadı. Mevcut seçim korundu.")
        elif outcome != "error" and self._state != "error":
            message = "İlk kare hazır; referans noktalarını seçin." if self.calibration_view.has_frame else "Önizleme durduruldu."
            self.calibration_view.set_status(message)
            self._set_state("idle", "● " + message)
        else:
            self._refresh_controls()
        if self._logging_out:
            QTimer.singleShot(0, self._complete_logout)
        elif self._closing:
            QTimer.singleShot(0, self.close)

    def _initialize_radar(self) -> None:
        self.radar.reset()
        self.radar.modeBanner.setText(
            "GERÇEK ANALİZ · Video, kalibrasyon, yetki ve yerel modeller worker içinde doğrulanır. DB kayıt sonucu ayrıca gösterilir."
            if self.analysis_service is not None else
            "GERÇEK ANALİZ · Veritabanı oturumu henüz bağlı değil; analiz başlatılamaz.")
        self.radar.limitValue.setText("—")
        self.radar.startButton.setText("Analizi başlat")
        message = ("● Entegrasyon bekliyor · Gerçek analiz başlatılamaz."
                   if self.analysis_service is None and self._analysis_factory is None else
                   "● Hazır · Video seçin, kalibrasyonu uygulayın; yerel model kontrolü başlatmada yapılır.")
        self._set_state("idle", message)

    def _refresh_controls(self) -> None:
        active = self.session.is_running or self.preview_session.is_running or self._state in {"starting", "running", "stopping"}
        ready = ((self._analysis_factory is not None or self.analysis_service is not None)
                         and self._video_path is not None and self.calibration_data is not None)
        authorized = bool(self._identity and self._identity.can("radar")) and not self._logging_out
        reason = ("Kalibrasyon hazırlanıyor." if self.preview_session.is_running else
                  "Radar çalışıyor." if active else "Önce video seçin." if not self._video_path else
                  "Ölçüleri tamamlayıp kalibrasyonu uygulayın." if not self.calibration_data else
                  "Tahmini hızları kayıt oluşturmadan gösterir." if self._estimated else "Radar analizini başlatır.")
        self.radar.startButton.setToolTip(reason)
        self.radar.startButton.setEnabled(not active and ready and not self._closing and authorized)
        self.radar.stopButton.setEnabled(active and self._state in {"starting", "running"})
        self.radar.selectButton.setEnabled((not active or self._suggestion_job is not None) and not self._closing and authorized)
        self.radar.displayControls.setEnabled(not self._closing and authorized)
        self.logoutButton.setEnabled(self._identity is not None and not self._logging_out)
        self.calibration_view.set_locked(active or self._logging_out or self._closing)
        self.admin_view.set_locked(active or self._logging_out or self._closing)

    def _set_state(self, state: str, message: str) -> None:
        self._state = state
        self.footerStatus.setText(message)
        self.footerStatus.setToolTip("")
        self.footerStatus.setStyleSheet("color: #ff8798;" if state == "error" else "color: #83b8f2;")
        self._refresh_controls()

    @pyqtSlot()
    def select_video(self) -> None:
        if not self.authorize_action("radar"):
            return
        if (self.session.is_running or self._closing or (self.preview_session.is_running and not self._suggestion_job)):
            self.footerStatus.setText("● Aktif işlem sırasında video değiştirilemez.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Analiz edilecek videoyu seçin", "",
            "Video dosyaları (*.mp4 *.avi *.mkv *.mov);;Tüm dosyalar (*)",
        )
        if not path:
            return
        if not Path(path).is_file():
            self._on_error(WorkerError("Seçilen video dosyası bulunamadı.", "FileNotFoundError", path))
            return
        path = str(Path(path).resolve())
        if self._suggestion_job:
            if path != self._video_path or self._pending_video:
                self._pending_video = path
                self._request += 1
                self.preview_session.stop()
            return
        self._open_video(path)

    def _open_video(self, path):
        self._request += 1
        self._cache = self._proposal = None
        self._video_path = path
        self.calibration_view.set_video(path)
        name = Path(path).name
        self.radar.fileLabel.setText(name if len(name) <= 34 else name[:30] + "…")
        self.radar.fileLabel.setToolTip(path)
        self._set_state("idle", "● Video seçildi.")
        if self._preview_pipeline_factory is FirstFramePipeline and Path(path).is_file() and Path(path).stat().st_size:
            self._start_suggestion(automatic=True)

    @pyqtSlot()
    def start_processing(self) -> None:
        if not self.authorize_action("radar"):
            return
        if self.session.is_running or self.preview_session.is_running or self._closing:
            return
        if ((self._analysis_factory is None and self.analysis_service is None)
                or self._video_path is None or self.calibration_data is None):
            self._set_state("idle", "● Gerçek analiz için doğrulanmış oturum, video seçimi ve kalibrasyon gerekiyor.")
            return
        self.radar.reset()
        self.last_error = None
        self._set_state("starting", "● Başlatılıyor · İşleme oturumu hazırlanıyor…")
        if self._estimated:
            self.radar.set_alarm(False, "Tahmini hız · İhlal değerlendirmesi ve kayıt kapalı")
            if self.analysis_service is None:
                self._set_state("error", "Önizleme servisi bağlı değil.")
                return
        if self._analysis_factory is None or self._estimated:
            service, identity = self.analysis_service, self._identity
            path, calibration = self._video_path, self.calibration_data
            factory = lambda: service.prepare(identity, path, calibration)
        else:
            path, analysis = self._video_path, self._analysis_factory
            factory = lambda: analysis(path)  # Constructed by VideoWorker, not the GUI.
        try:
            self.session.start(factory, preview_size=(1920, 1080))
        except Exception as error:
            self._on_error(WorkerError(f"Oturum başlatılamadı: {error}", type(error).__name__, traceback.format_exc()))

    @pyqtSlot()
    def stop_processing(self) -> None:
        if self.session.is_running or self.preview_session.is_running:
            if self._suggestion_job is not None:
                self.calibration_view.cancelButton.setEnabled(False)
            self.session.stop()
            self.preview_session.stop()
            self._set_state("stopping", "● Durduruluyor · Devam eden işlemin tamamlanması bekleniyor…")

    @pyqtSlot()
    def _on_started(self) -> None:
        if self._state != "stopping":
            self._set_state("running", "● Tahmini önizleme · Kayıt kapalı" if self._estimated else
                            "● İşlem devam ediyor · Gerçek analiz")

    @pyqtSlot(object)
    def _on_frame(self, result) -> None:
        try:
            self.radar.show_frame(result)
        except Exception as error:
            self.session.stop()
            self._on_error(WorkerError(f"Önizleme gösterilemedi: {error}", type(error).__name__, traceback.format_exc()))

    @pyqtSlot(object)
    def _on_violation(self, event) -> None:
        self.radar.show_violation(event)

    @pyqtSlot(object)
    def _on_error(self, error: WorkerError) -> None:
        self.last_error = error
        # FIX-PLATE-11: preserve the traceback; generic DB wording is not a diagnosis.
        logging.getLogger(__name__).error('%s\n%s', error.message, error.details)
        self._set_state("error", "● Hata · " + error.message)
        self.footerStatus.setToolTip(error.details)
        self.radar.set_alarm(True, "● İşlem hatası · " + error.message + " · DB kayıt başarısı varsayılmadı.")

    @pyqtSlot(str)
    def _on_finished(self, outcome: str) -> None:
        self.radar.finish_metrics()
        if outcome == "error" or self._state == "error":
            self._refresh_controls()
        else:
            message = "İşlem tamamlandı" if outcome == "completed" else "İşlem durduruldu"
            self._set_state(outcome, "● " + message)
        if self._logging_out:
            QTimer.singleShot(0, self._complete_logout)
        elif self._closing:
            QTimer.singleShot(0, self.close)


    @pyqtSlot()
    def logout(self) -> None:
        if self._logging_out:
            return
        self._logging_out = True
        self._auth_timer.stop()
        if self._auth_service is not None:
            self._auth_service.revoke(self._identity)
        self._identity = None  # Revoke operation access immediately, even while stopping.
        self.sessionInfo.setText("Oturum kapatılıyor…")
        self.adminNav.setEnabled(False)
        self.archive_view.cancel()
        self.archive_view.close_evidence()
        self.report_view.cancel()
        if self.session.is_running or self.preview_session.is_running or self.archive_view.busy or self.report_view.busy:
            self.stop_processing()
            self.footerStatus.setText("● Çıkış yapılıyor · Video ve rapor işlemlerinin durması bekleniyor…")
        else:
            self._complete_logout()

    @pyqtSlot()
    def _complete_logout(self) -> None:
        if self.session.is_running or self.preview_session.is_running or self.archive_view.busy or self.report_view.busy:
            return
        self.radar.reset()
        self._video_path = None
        self.calibration_view.set_video(None)
        self.admin_view.passwordInput.clear()
        self.archive_view.clear()
        self.report_view.clear()
        self.logout_requested.emit()  # Controller shows login before closing this window.
        self.close()

    def closeEvent(self, event) -> None:
        self.archive_view.close_evidence()
        if self.session.is_running or self.preview_session.is_running or self.archive_view.busy or self.report_view.busy:
            event.ignore()
            self._closing = True
            self.stop_processing()
            self.archive_view.cancel()
            self.report_view.cancel()
            self.footerStatus.setText("● Pencere kapatılıyor · İşleme thread'inin durması bekleniyor…")
        else:
            self._auth_timer.stop()
            if self._auth_service is not None:
                self._auth_service.revoke(self._identity)
            self.session.shutdown()
            self.preview_session.shutdown()
            event.accept()
