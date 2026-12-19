from threading import Event
import time

import pytest
from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLineEdit
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cezai.core.observers import ViolationSubject
from cezai.ui.application import ApplicationController
from cezai.ui.auth import AuthService, UserIdentity
from cezai.ui.login_window import LoginWindow
from cezai.ui.main_window import MainWindow
from cezai.ui.workers import WorkerError
from src.database.connection import init_db


PASSWORD = "Test-icin-uzun-parola!"


@pytest.fixture
def service(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "login_users.db"))
    auth = AuthService(sessionmaker(bind=engine), lambda: init_db(bind=engine))
    auth.initialize()
    yield auth
    engine.dispose()


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Qt authentication operation did not finish")
        QTest.qWait(5)


def test_first_setup_password_visibility_and_enter_key(service):
    login = LoginWindow(service)
    login.show()
    identities = []
    login.authenticated.connect(identities.append)
    assert login.confirmEdit.isVisible()
    assert login.submitButton.text() == "İlk yöneticiyi oluştur"
    login.usernameEdit.setText("owner")
    login.passwordEdit.setText(PASSWORD)
    login.confirmEdit.setText(PASSWORD)
    login.showPassword.setChecked(True)
    assert login.passwordEdit.echoMode() == QLineEdit.EchoMode.Normal
    login.showPassword.setChecked(False)
    assert login.passwordEdit.echoMode() == QLineEdit.EchoMode.Password
    QTest.keyClick(login.confirmEdit, Qt.Key.Key_Return)
    assert len(identities) == 1 and identities[0].role == "admin"
    assert not login.passwordEdit.text() and not login.confirmEdit.text()
    login.close()


def test_setup_mismatch_and_wrong_login_are_visible_without_password_retention(service):
    login = LoginWindow(service)
    login.usernameEdit.setText("owner")
    login.passwordEdit.setText(PASSWORD)
    login.confirmEdit.setText("different")
    login.submit()
    assert login.errorLabel.text() == "Şifreler eşleşmiyor."
    assert service.needs_initial_admin()
    service.create_first_admin("owner", PASSWORD)
    login.refresh_mode()
    assert login.confirmEdit.isHidden()
    login.passwordEdit.setText("wrong")
    login.submit()
    assert "Kullanıcı adı veya şifre hatalı" in login.errorLabel.text()
    assert not login.passwordEdit.text()
    login.close()


def test_stale_setup_dialog_cannot_create_second_admin(service):
    login = LoginWindow(service)
    service.create_first_admin("existing_owner", PASSWORD)
    login.usernameEdit.setText("another_owner")
    login.passwordEdit.setText(PASSWORD)
    login.confirmEdit.setText(PASSWORD)
    login.submit()
    assert "zaten kullanıcı var" in login.errorLabel.text()
    assert login.submitButton.text() == "Giriş yap"
    login.close()


def test_operator_navigation_and_operation_entry_are_guarded():
    window = MainWindow(identity=UserIdentity(1, "operator_user", "operator"))
    assert window.sessionInfo.text() == "operator_user · Operatör"
    assert not window.adminNav.isEnabled()
    window._navigate("Yönetim")  # direct call cannot bypass a disabled button
    assert window.pages.currentWidget() is window.radar
    assert not window.authorize_action("settings")
    assert not window.authorize_action("users")
    window._navigate("Kalibrasyon")
    assert window.pages.currentWidget() is window.radar
    assert not window.authorize_action("radar")
    window.close()


def test_admin_access_and_unauthenticated_default():
    admin = MainWindow(identity=UserIdentity(1, "owner", "admin"))
    assert admin.adminNav.isEnabled()
    assert admin.authorize_action("settings") and admin.authorize_action("users")
    admin._navigate("Yönetim")
    assert admin.placeholderTitle.text() == "Yönetim"
    admin.close()
    anonymous = MainWindow()
    assert not anonymous.radar.startButton.isEnabled()
    anonymous.start_processing()
    assert not anonymous.session.is_running
    assert "yetkiniz yok" in anonymous.footerStatus.text()
    anonymous.close()


def test_controller_login_and_logout_returns_to_login(service):
    identity = service.create_first_admin("owner", PASSWORD)
    controller = ApplicationController(service)
    controller.show()
    controller.login.usernameEdit.setText("owner")
    controller.login.passwordEdit.setText(PASSWORD)
    controller.login.submit()
    window = controller.main_window
    assert window.isVisible() and not controller.login.isVisible()
    assert window.sessionInfo.text() == identity.username + " · Yönetici"
    window.logoutButton.click()
    assert controller.main_window is None
    assert controller.login.isVisible()
    assert not controller.login.passwordEdit.text()
    assert not controller.login.usernameEdit.text()
    controller.login.hide()  # avoid quitting the test QApplication


def test_logout_preserves_video_error_message_on_login(service):
    identity = service.create_first_admin("owner", PASSWORD)
    controller = ApplicationController(service)
    controller._authenticated(identity)
    controller.main_window._on_error(WorkerError("DB bağlantısı kesildi", "RuntimeError", "details"))
    controller.main_window.logout()
    assert "DB bağlantısı kesildi" in controller.login.errorLabel.text()
    controller.login.hide()


def test_logout_waits_for_video_thread_and_revokes_access_immediately():
    entered, release = Event(), Event()
    class SlowPipeline:
        def __init__(self):
            self.subject = ViolationSubject()
        def run(self, *, should_stop):
            entered.set()
            while not release.is_set():
                time.sleep(.001)
            if False:
                yield
    window = MainWindow(identity=UserIdentity(1, "owner", "admin"), analysis_factory=lambda path: SlowPipeline())
    window._video_path = "test.mp4"
    window.calibration_data = object()
    window.show()
    logged_out = []
    window.logout_requested.connect(lambda: logged_out.append(True))
    try:
        window.start_processing()
        wait_for(entered.is_set)
        window.logout()
        assert not logged_out
        assert window.session.is_running
        assert not window.authorize_action("users")
        assert not window.radar.startButton.isEnabled()
    finally:
        release.set()
    wait_for(lambda: bool(logged_out))
    assert not window.session.is_running
    assert not window.isVisible()
    assert window.radar.vehicleTable.rowCount() == 0
    window.close()
