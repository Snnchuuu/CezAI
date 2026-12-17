"""Designer login and first-run setup; credential work stays in AuthService."""

from pathlib import Path

from PyQt6 import uic
from PyQt6.QtCore import pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QDialog, QLineEdit

from cezai.ui.auth import AuthService, AuthenticationError, AuthStorageError, FirstAdminExistsError
from cezai.ui.theme import STYLESHEET


class LoginWindow(QDialog):
    authenticated = pyqtSignal(object)

    def __init__(self, service: AuthService) -> None:
        super().__init__()
        uic.loadUi(str(Path(__file__).with_name("login_window.ui")), self)
        self.service = service
        self._setup_mode = False
        self._busy = False
        self.setStyleSheet(STYLESHEET + """
            QLineEdit { background: #152339; border: 1px solid #344a68;
                        border-radius: 6px; padding: 10px; color: #edf4ff; }
            QLineEdit:focus { border-color: #4e9bfa; }
            QLabel#loginTitle { font-size: 20px; font-weight: 600; }
            QLabel#loginDescription, QLabel#loginNote { color: #91a7c2; }
            QLabel#errorLabel { color: #ff8798; }
            QPushButton#submitButton { background: #2877df; color: white; padding: 12px; }
        """)
        self.showPassword.toggled.connect(self._show_password)
        self.showPassword.setToolTip("Yazdığınız parolayı ekranda görünür yapar.")
        self.submitButton.clicked.connect(self.submit)
        self.refresh_mode()

    def clear_credentials(self) -> None:
        self.passwordEdit.clear()
        self.confirmEdit.clear()
        self.showPassword.setChecked(False)

    def refresh_mode(self) -> None:
        self.clear_credentials()
        self.errorLabel.clear()
        try:
            self._setup_mode = self.service.needs_initial_admin()
        except AuthStorageError as error:
            self.errorLabel.setText(str(error))
            self.submitButton.setEnabled(False)
            return
        self.submitButton.setEnabled(True)
        self.confirmLabel.setVisible(self._setup_mode)
        self.confirmEdit.setVisible(self._setup_mode)
        self.loginTitle.setText("İlk yönetici hesabını oluşturun" if self._setup_mode else "Radar kontrol merkezine giriş")
        self.loginDescription.setText(
            "İlk kurulum: en az 12 karakterli bir şifre seçin (en çok 72 UTF-8 baytı). "
            "Bu işlem yalnızca hiç kullanıcı yokken kullanılabilir."
            if self._setup_mode else "Kullanıcı adınız ve şifrenizle oturum açın.")
        self.submitButton.setText("İlk yöneticiyi oluştur" if self._setup_mode else "Giriş yap")

    @pyqtSlot(bool)
    def _show_password(self, visible: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        self.passwordEdit.setEchoMode(mode)
        self.confirmEdit.setEchoMode(mode)

    @pyqtSlot()
    def submit(self) -> None:
        if self._busy or not self.submitButton.isEnabled():
            return
        self._busy = True
        self.submitButton.setEnabled(False)
        self.errorLabel.clear()
        identity = None
        try:
            if self._setup_mode:
                if self.passwordEdit.text() != self.confirmEdit.text():
                    raise AuthenticationError("Şifreler eşleşmiyor.")
                identity = self.service.create_first_admin(self.usernameEdit.text(), self.passwordEdit.text())
            else:
                identity = self.service.authenticate(self.usernameEdit.text(), self.passwordEdit.text())
        except FirstAdminExistsError as error:
            self.refresh_mode()  # Another app instance may have completed setup.
            self.errorLabel.setText(str(error))
        except (AuthenticationError, AuthStorageError) as error:
            self.errorLabel.setText(str(error))
        finally:
            self.clear_credentials()
            self._busy = False
            self.submitButton.setEnabled(True)
        if identity is not None:
            self.authenticated.emit(identity)

    def reject(self) -> None:
        self.clear_credentials()
        super().reject()
