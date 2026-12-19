"""Designer management tabs; database authorization lives in AdminService."""

from pathlib import Path

from PyQt6 import uic
from PyQt6.QtCore import pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QSpinBox, QMessageBox, QWidget,
)

from cezai.penalty.policy import PenaltyPolicy, PenaltyTier
from cezai.ui.admin_service import AdminService, AnalysisConfiguration, VEHICLE_NAMES
from cezai.ui.auth import AuthStorageError, SessionExpiredError, require_permission
from cezai.ui.radar_view import RadarView


class AdminView(QWidget):
    session_invalidated = pyqtSignal(str)

    def __init__(self, service: AdminService | None, identity_provider, parent=None) -> None:
        super().__init__(parent)
        uic.loadUi(str(Path(__file__).with_name("admin_view.ui")), self)
        self.service, self._identity = service, identity_provider
        self._locked = False
        self.speed_inputs = {}
        for name, label in VEHICLE_NAMES.items():
            spin = self._decimal(0, 10000)
            spin.setSuffix(" km/sa")
            self.speed_inputs[name] = spin
            self.speedForm.addRow(label, spin)
        RadarView._setup_table(self.tierTable, ["Alt eşik (%)", "Tutar (TL)", "Ceza puanı", "Alt sınır dahil"])
        RadarView._setup_table(self.usersTable, ["Kimlik", "Kullanıcı adı", "Rol"])
        self.usersTable.itemSelectionChanged.connect(self._selected)
        self.reloadSettings.clicked.connect(self.reload)
        self.saveSettings.clicked.connect(self.save_configuration)
        self.createUser.clicked.connect(self.create_user)
        self.changeRole.clicked.connect(self.change_role)
        self.resetPassword.clicked.connect(self.reset_password)
        self.deleteUser.clicked.connect(self.delete_user)
        # FIX-RELEASE-01: one shared admin; no role or account creation controls.
        self.tabs.setTabText(1, 'Hesap güvenliği')
        for widget in (self.usernameInput, self.roleInput, self.createUser,
                       self.changeRole, self.deleteUser):
            widget.hide()
        self.usernameLabel.hide()
        self.roleLabel.hide()
        self.usersNote.setText('Ortak yerel demo hesabı · Parola değişikliği tüm açık oturumları kapatır. '
                               'Varsayılan demo bilgileri README dosyasında yer alır.')
        # Designer form labels are hidden together with their fields.
        for widget in (self.usernameInput, self.roleInput):
            layout = widget.parentWidget().layout()
            if hasattr(layout, 'labelForField'):
                label = layout.labelForField(widget)
                if label is not None:
                    label.hide()
        self.setStyleSheet("""
            QTabBar::tab { background: #15243a; color: #9eb3ce; padding: 12px 22px; }
            QTabBar::tab:selected { background: #20446d; color: #cbe5ff; }
            QTabWidget::pane { border: 1px solid #2b405c; }
            QLineEdit, QDoubleSpinBox, QSpinBox { background: #17283f; color: #e0edff;
                border: 1px solid #34516f; border-radius: 4px; padding: 7px; }
        """)
        self.set_locked(False)

    @staticmethod
    def _decimal(minimum, maximum):
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(minimum, maximum)
        return spin

    @staticmethod
    def _set_value(spin, value):
        if not spin.minimum() <= value <= spin.maximum():
            raise ValueError("Kayıtlı değer formun sayı aralığını aşıyor; otomatik olarak değiştirilmedi.")
        spin.setValue(value)

    def _allowed(self) -> bool:
        try:
            require_permission(self._identity(), "settings")
            if self.service is None:
                raise ValueError("Yönetim servisi bağlı değil.")
            return True
        except (PermissionError, ValueError) as error:
            self._status(str(error), True)
            return False

    def _status(self, message, error=False):
        self.adminStatus.setText(message)
        self.adminStatus.setStyleSheet("color: #ff8798;" if error else "color: #80d6b6;")

    def _operation(self, action, message, *, invalidate=False, reload_users=False):
        if not self._allowed():
            self.passwordInput.clear()
            return
        try:
            action()
            self._status(message)
            if invalidate:
                self.session_invalidated.emit("Hesap güvenliği değişti. Tüm oturumlar için yeniden giriş gerekiyor.")
            elif reload_users:
                self._load_users()
        except SessionExpiredError as error:
            self._status(str(error), True)
            self.session_invalidated.emit(str(error))
        except (ValueError, TypeError, PermissionError, AuthStorageError) as error:
            self._status(str(error), True)
        finally:
            self.passwordInput.clear()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        authorized = bool(self.service and self._identity() and self._identity().can("settings"))
        self.tabs.setEnabled(authorized)
        self.saveSettings.setEnabled(authorized and not locked)
        self.reloadSettings.setEnabled(authorized and not locked)
        for spin in self.speed_inputs.values():
            spin.setEnabled(authorized and not locked)
        self.tierTable.setEnabled(authorized and not locked)

    @pyqtSlot()
    def reload(self) -> None:
        if self._locked:
            self._status("Aktif işlem sırasında ayar formu yenilenemez.", True)
            return
        if not self._allowed():
            return
        def load():
            config = self.service.load_configuration(self._identity())
            for name, value in config.speed_limits.items():
                self._set_value(self.speed_inputs[name], value)
            self.tierTable.setRowCount(len(config.penalty_policy.tiers))
            for row, tier in enumerate(config.penalty_policy.tiers):
                for column, value in enumerate((tier.min_excess_percentage, tier.fine_amount)):
                    spin = self._decimal(0, 1_000_000_000)
                    self._set_value(spin, value)
                    self.tierTable.setCellWidget(row, column, spin)
                points = QSpinBox()
                points.setRange(0, 100000)
                self._set_value(points, tier.penalty_points)
                self.tierTable.setCellWidget(row, 2, points)
                inclusive = QCheckBox()
                inclusive.setChecked(tier.lower_bound_inclusive)
                self.tierTable.setCellWidget(row, 3, inclusive)
            self._load_users()
        self._operation(load, "Ayarlar yüklendi. Kayıt yoksa proje başlangıç değerleri gösterilir.")

    def _load_users(self):
        users = self.service.list_users(self._identity())
        self.usersTable.setRowCount(len(users))
        for row, user in enumerate(users):
            RadarView._row(self.usersTable, row, (user.user_id, user.username, user.role))

    def _selected_id(self):
        row = self.usersTable.currentRow()
        if row < 0:
            raise ValueError("Önce tablodan bir kullanıcı seçin.")
        return int(self.usersTable.item(row, 0).text())

    @pyqtSlot()
    def _selected(self):
        row = self.usersTable.currentRow()
        if row >= 0 and self.usersTable.item(row, 2):
            self.roleInput.setCurrentIndex(1 if self.usersTable.item(row, 2).text() == "admin" else 0)

    @pyqtSlot()
    def save_configuration(self):
        if self._locked:
            self._status("Aktif analiz sırasında ayarlar değiştirilemez.", True)
            return
        def save():
            tiers = tuple(PenaltyTier(
                self.tierTable.cellWidget(row, 0).value(), self.tierTable.cellWidget(row, 1).value(),
                self.tierTable.cellWidget(row, 2).value(), self.tierTable.cellWidget(row, 3).isChecked(),
            ) for row in range(self.tierTable.rowCount()))
            config = AnalysisConfiguration({name: spin.value() for name, spin in self.speed_inputs.items()}, PenaltyPolicy(tiers))
            self.service.save_configuration(self._identity(), config)
        self._operation(save, "Ayarlar kaydedildi. Yeni analiz oturumları bu yapılandırmayı kullanabilir.")

    @pyqtSlot()
    def create_user(self):
        self._operation(lambda: self.service.create_user(
            self._identity(), self.usernameInput.text(), self.passwordInput.text(),
            "admin" if self.roleInput.currentIndex() == 1 else "operator"),
            "Kullanıcı oluşturuldu.", reload_users=True)

    @pyqtSlot()
    def change_role(self):
        self._operation(lambda: self.service.change_role(
            self._identity(), self._selected_id(), "admin" if self.roleInput.currentIndex() == 1 else "operator"),
            "Rol değiştirildi. Yeniden giriş gerekiyor.", invalidate=True)

    @pyqtSlot()
    def reset_password(self):
        if not self._allowed():
            self.passwordInput.clear()
            return
        if QMessageBox.question(self, "Parola yenileme onayı",
                                "Seçilen kullanıcının parolası yenilensin mi? Tüm açık oturumlar geçersiz olacak.",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            self.passwordInput.clear()
            return
        self._operation(lambda: self.service.reset_password(self._identity(), self._selected_id(), self.passwordInput.text()),
                        "Parola yenilendi. Yeniden giriş gerekiyor.", invalidate=True)

    @pyqtSlot()
    def delete_user(self):
        if not self._allowed():
            return
        if QMessageBox.question(self, "Kullanıcı silme onayı",
                                "Seçilen kullanıcı kalıcı olarak silinsin mi? Tüm açık oturumlar geçersiz olacak.",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self._operation(lambda: self.service.delete_user(self._identity(), self._selected_id()),
                        "Kullanıcı silindi. Yeniden giriş gerekiyor.", invalidate=True)
