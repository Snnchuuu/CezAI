"""Switch between login and radar; no persistent SQLAlchemy session is held."""

from PyQt6.QtCore import QObject, pyqtSlot
from PyQt6.QtWidgets import QApplication

from cezai.ui.auth import AuthService
from cezai.ui.login_window import LoginWindow
from cezai.ui.main_window import MainWindow


class ApplicationController(QObject):
    def __init__(self, service: AuthService, window_factory=MainWindow) -> None:
        super().__init__()
        self.service = service
        self._window_factory = window_factory
        self.login = LoginWindow(service)
        self.main_window = None
        self.login.authenticated.connect(self._authenticated)
        self.login.rejected.connect(self._login_closed)

    def show(self) -> None:
        self.login.show()

    @pyqtSlot(object)
    def _authenticated(self, identity) -> None:
        if self.main_window is not None:
            return
        self.main_window = self._window_factory(identity=identity, auth_service=self.service)
        self.main_window.logout_requested.connect(self._logged_out)
        self.main_window.show()
        self.login.hide()

    @pyqtSlot()
    def _logged_out(self) -> None:
        old_window = self.main_window
        self.main_window = None
        self.login.usernameEdit.clear()
        self.login.refresh_mode()
        if old_window is not None and old_window.last_error is not None:
            self.login.errorLabel.setText("Video oturumu hata bildirdi: " + old_window.last_error.message)
        elif old_window is not None and old_window.logout_notice:
            self.login.errorLabel.setText(old_window.logout_notice)
        self.login.show()
        if old_window is not None:
            old_window.deleteLater()

    @pyqtSlot()
    def _login_closed(self) -> None:
        if self.main_window is None:
            QApplication.instance().quit()
