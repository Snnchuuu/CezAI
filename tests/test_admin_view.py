from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox
import time
import pytest
from threading import Event

from cezai.ui.admin_service import AdminService
from cezai.ui.admin_view import AdminView
from cezai.ui.application import ApplicationController
from cezai.ui.auth import AuthService, AuthStorageError


PASSWORD = "Test-icin-uzun-parola!"
NEW_PASSWORD = "Yeni-test-parolasi-2026!"


def select_user(view, username):
    for row in range(view.usersTable.rowCount()):
        if view.usersTable.item(row, 1).text() == username:
            view.usersTable.selectRow(row)
            return
    raise AssertionError("user row missing")


def test_admin_tabs_load_save_and_hide_credential_material(management_db):
    _, service, _, owner = management_db
    view = AdminView(service, lambda: owner)
    view.reload()
    assert view.tabs.tabText(0) == "Sistem ayarları"
    assert view.tabs.tabText(1) == "Hesap güvenliği"
    assert view.tierTable.rowCount() == 3
    assert view.usersTable.columnCount() == 3
    assert view.speed_inputs["car"].value() == 140
    view.speed_inputs["car"].setValue(120)
    view.tierTable.cellWidget(0, 1).setValue(2000)
    view.save_configuration()
    assert "kaydedildi" in view.adminStatus.text()
    assert service.load_configuration(owner).speed_limits["car"] == 120
    assert service.load_configuration(owner).penalty_policy.tiers[0].fine_amount == 2000
    for row in range(view.usersTable.rowCount()):
        for column in range(3):
            assert PASSWORD not in view.usersTable.item(row, column).text()
            assert "$2b$" not in view.usersTable.item(row, column).text()
    view.close()


def test_save_failure_and_active_lock_never_report_success(management_db, monkeypatch):
    _, service, _, owner = management_db
    view = AdminView(service, lambda: owner)
    view.reload()
    view.set_locked(True)
    view.save_configuration()
    assert "Aktif" in view.adminStatus.text()
    assert not view.saveSettings.isEnabled()
    view.set_locked(False)
    def fail(*args):
        raise AuthStorageError("test yazma hatası")
    monkeypatch.setattr(service, "save_configuration", fail)
    view.save_configuration()
    assert "test yazma hatası" == view.adminStatus.text()
    assert "kaydedildi" not in view.adminStatus.text()
    view.close()


def test_ui_create_user_and_confirmation_cancel_are_non_destructive(management_db, monkeypatch):
    auth, service, _, owner = management_db
    view = AdminView(service, lambda: owner)
    view.reload()
    view.usernameInput.setText("operator1")
    view.passwordInput.setText(PASSWORD)
    assert view.createUser.isHidden() and view.roleInput.isHidden()
    service.create_user(owner, "operator1", PASSWORD, "admin")
    view.reload()
    assert view.usersTable.rowCount() == 2
    assert not view.passwordInput.text()
    select_user(view, "operator1")
    view.passwordInput.setText(NEW_PASSWORD)
    asked = []
    def cancel(*args):
        asked.append(True)
        return QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", cancel)
    view.reset_password()
    view.delete_user()
    assert len(asked) == 2
    assert auth.authenticate("operator1", PASSWORD).role == "admin"
    assert len(service.list_users(owner)) == 2
    assert not view.passwordInput.text()
    view.close()


def test_operator_ui_and_direct_calls_are_denied(management_db):
    auth, service, _, owner = management_db
    service.create_user(owner, "operator1", PASSWORD, "admin")
    from cezai.ui.auth import UserIdentity
    operator = UserIdentity(owner.user_id, "retired", "operator")
    view = AdminView(service, lambda: operator)
    assert not view.tabs.isEnabled()
    view.usernameInput.setText("intruder")
    view.passwordInput.setText(PASSWORD)
    view.roleInput.setCurrentIndex(1)
    view.create_user()
    assert "yetkiniz yok" in view.adminStatus.text()
    assert len(service.list_users(owner)) == 2
    view.close()


def test_role_change_returns_to_login_with_revocation_notice(management_db):
    auth, service, _, owner = management_db
    controller = ApplicationController(auth)
    controller._authenticated(owner)
    window = controller.main_window
    window.adminNav.click()
    assert window.admin_view.changeRole.isHidden()
    with pytest.raises(ValueError, match='rol değiştirme kapalı'):
        service.change_role(owner, owner.user_id, 'operator')
    assert controller.main_window is window
    window.close(); controller.login.hide()


def test_cross_instance_password_reset_is_detected_by_session_poll(management_db):
    auth, service, sessions, owner = management_db
    service.create_user(owner, "other_admin", PASSWORD, "admin")
    controller = ApplicationController(auth)
    controller._authenticated(owner)
    external_auth = AuthService(sessions)
    other = external_auth.authenticate("other_admin", PASSWORD)
    AdminService(external_auth).reset_password(other, owner.user_id, NEW_PASSWORD)
    deadline = time.monotonic() + 3
    while controller.main_window is not None and time.monotonic() < deadline:
        QTest.qWait(20)
    assert controller.main_window is None
    assert "Yeniden giriş" in controller.login.errorLabel.text()
    controller.login.hide()


@pytest.mark.parametrize("operation", ["reset", "delete"])
def test_confirmation_yes_executes_and_requests_relogin(management_db, monkeypatch, operation):
    auth, service, _, owner = management_db
    service.create_user(owner, "operator1", PASSWORD, "admin")
    view = AdminView(service, lambda: owner)
    view.reload()
    select_user(view, "operator1")
    notices = []
    view.session_invalidated.connect(notices.append)
    view.passwordInput.setText(NEW_PASSWORD)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    if operation == "reset":
        view.reset_password()
        assert auth.authenticate("operator1", NEW_PASSWORD).role == "admin"
    else:
        view.delete_user()
        with pytest.raises(ValueError):
            auth.authenticate("operator1", PASSWORD)
    assert len(notices) == 1
    assert not view.passwordInput.text()
    view.close()


def test_real_video_session_blocks_settings_at_ui_and_service(management_db):
    from cezai.core.observers import ViolationSubject
    from cezai.ui.main_window import MainWindow
    from cezai.ui.admin_service import project_configuration
    auth, service, _, owner = management_db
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
    window = MainWindow(identity=owner, auth_service=auth, analysis_factory=lambda path: SlowPipeline())
    window._video_path = "test.mp4"
    window.calibration_data = object()
    try:
        window.start_processing()
        assert entered.wait(2)
        assert not window.admin_view.saveSettings.isEnabled()
        with pytest.raises(ValueError, match="Aktif"):
            service.save_configuration(owner, project_configuration())
    finally:
        release.set()
        window.close()
        deadline = time.monotonic() + 5
        while window.session.is_running and time.monotonic() < deadline:
            QTest.qWait(5)
        window.close()
    assert not window.session.is_running
