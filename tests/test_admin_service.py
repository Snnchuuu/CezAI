from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError

from cezai.core.vehicle_factory import VehicleFactory
from cezai.penalty.policy import PenaltyPolicy, PenaltyTier
from cezai.ui.admin_service import (
    AdminService, AnalysisConfiguration, CONFIGURATION_KEY, project_configuration,
)
from cezai.ui.auth import AuthService, AuthStorageError, SessionExpiredError, UserIdentity
from src.database.models import UserORM
from src.database.repository import SettingsRepository
from src.database.security import verify_password


PASSWORD = "Test-icin-uzun-parola!"
NEW_PASSWORD = "Yeni-test-parolasi-2026!"


def custom_configuration():
    return AnalysisConfiguration({"car": 120, "truck": 85, "bus": 95, "motorcycle": 105},
                                 PenaltyPolicy((PenaltyTier(5, 2500.5, 4, True), PenaltyTier(25, 5000, 12, True))))


def test_configuration_persists_after_new_service_and_uses_existing_patterns(management_db):
    auth, service, sessions, owner = management_db
    assert service.load_configuration(owner).speed_limits == {"car": 140, "truck": 90, "bus": 100, "motorcycle": 100}
    config = custom_configuration()
    service.save_configuration(owner, config)
    reopened = AuthService(sessions)
    loaded = AdminService(reopened).load_configuration(reopened.authenticate("owner", PASSWORD))
    assert loaded.to_json() == config.to_json()
    for kind, limit in loaded.speed_limits.items():
        assert VehicleFactory.create_vehicle(kind, 1, limit).get_speed_limit() == limit
    options = loaded.pipeline_options()
    assert options["strategy"].calculate_details(126, 120).fine_amount == 2500.5
    assert options["strategy"].calculate_details(126, 120).penalty_points == 4
    options["speed_limits"]["car"] = 10
    assert loaded.speed_limits["car"] == 120
    assert loaded.pipeline_options()["strategy"] is not options["strategy"]


@pytest.mark.parametrize("limits", [{"car": 100}, {"car": 0, "truck": 90, "bus": 100, "motorcycle": 100},
    {"car": float("nan"), "truck": 90, "bus": 100, "motorcycle": 100}])
def test_invalid_speed_configuration_rejected(limits):
    with pytest.raises(ValueError):
        AnalysisConfiguration(limits, project_configuration().penalty_policy)


def test_invalid_tiers_and_corrupt_stored_settings_fail_closed(management_db):
    _, service, sessions, owner = management_db
    with pytest.raises(ValueError):
        PenaltyPolicy((PenaltyTier(30, 10, 1, True), PenaltyTier(10, 20, 2, True)))
    with sessions() as session:
        SettingsRepository(session).set_setting(CONFIGURATION_KEY, '{"schema_version":999}')
    with pytest.raises(ValueError, match="geçersiz"):
        service.load_configuration(owner)


def test_commit_failure_rolls_back_whole_configuration(management_db, monkeypatch):
    auth, service, sessions, owner = management_db
    original = project_configuration()
    service.save_configuration(owner, original)
    def fail_commit(session):
        raise SQLAlchemyError("simulated commit failure")
    def failing_factory():
        session = sessions()
        event.listen(session, "before_commit", fail_commit)
        return session
    with monkeypatch.context() as patch:
        patch.setattr(auth, "_session_factory", failing_factory)
        with pytest.raises(AuthStorageError):
            service.save_configuration(owner, custom_configuration())
    assert service.load_configuration(owner).to_json() == original.to_json()


def test_operator_and_forged_identity_cannot_manage(management_db):
    auth, service, _, owner = management_db
    operator = UserIdentity(owner.user_id, 'retired', 'operator')
    for operation in (lambda: service.save_configuration(operator, project_configuration()),
                      lambda: service.list_users(operator), lambda: service.load_configuration(operator)):
        with pytest.raises(PermissionError): operation()
    with pytest.raises(SessionExpiredError):
        service.list_users(UserIdentity(owner.user_id, 'owner', 'admin'))
    with pytest.raises(ValueError, match='Admin'):
        service.create_user(owner, 'operator1', PASSWORD, 'operator')


def test_create_duplicate_username_invalid_role_and_password(management_db):
    _, service, _, owner = management_db
    service.create_user(owner, "operator1", PASSWORD, "admin")
    assert {u.username for u in service.list_users(owner)} == {"owner", "operator1"}
    with pytest.raises(ValueError, match="zaten kayıtlı"):
        service.create_user(owner, "operator1", PASSWORD, "admin")
    with pytest.raises(ValueError):
        service.create_user(owner, "bad_role", PASSWORD, "superadmin")
    with pytest.raises(ValueError):
        service.create_user(owner, "bad_password", "short", "operator")
    summaries = service.list_users(owner)
    assert all(not hasattr(user, "password_hash") and user.session_token is None for user in summaries)


def test_role_change_invalidates_all_existing_sessions_across_auth_instances(management_db):
    auth, service, sessions, owner = management_db
    service.create_user(owner, 'another_admin', PASSWORD, 'admin')
    external_auth = AuthService(sessions)
    other = external_auth.authenticate('another_admin', PASSWORD)
    with pytest.raises(ValueError, match='rol değiştirme kapalı'):
        service.change_role(owner, other.user_id, 'operator')
    auth.validate_session(owner, 'radar')
    external_auth.validate_session(other, 'radar')


def test_password_reset_uses_bcrypt_and_invalidates_sessions(management_db):
    auth, service, sessions, owner = management_db
    service.create_user(owner, "operator1", PASSWORD, "admin")
    operator = auth.authenticate("operator1", PASSWORD)
    service.reset_password(owner, operator.user_id, NEW_PASSWORD)
    with pytest.raises(SessionExpiredError):
        auth.validate_session(operator, "radar")
    with pytest.raises(ValueError):
        auth.authenticate("operator1", PASSWORD)
    assert auth.authenticate("operator1", NEW_PASSWORD).role == "admin"
    with sessions() as session:
        user = session.get(UserORM, operator.user_id)
        assert user.password_hash != NEW_PASSWORD
        assert verify_password(NEW_PASSWORD, user.password_hash)


def test_delete_user_and_last_active_admin_protections(management_db):
    auth, service, _, owner = management_db
    for action in (lambda: service.delete_user(owner, owner.user_id),):
        with pytest.raises(ValueError, match="Son yönetici"):
            action()
    service.create_user(owner, "other_admin", PASSWORD, "admin")
    for action in (lambda: service.delete_user(owner, owner.user_id),):
        with pytest.raises(ValueError, match="Aktif yönetici"):
            action()
    other = auth.authenticate("other_admin", PASSWORD)
    service.delete_user(owner, other.user_id)
    fresh = auth.authenticate("owner", PASSWORD)
    assert len(service.list_users(fresh)) == 1
    with pytest.raises(SessionExpiredError):
        auth.validate_session(other, "radar")


def test_concurrent_admin_deletions_cannot_remove_both(management_db):
    auth, service, sessions, owner = management_db
    service.create_user(owner, "other_admin", PASSWORD, "admin")
    other = auth.authenticate("other_admin", PASSWORD)
    barrier = Barrier(2)
    def delete(pair):
        actor, target = pair
        barrier.wait()
        try:
            service.delete_user(actor, target.user_id)
            return True
        except (PermissionError, ValueError):
            return False
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(delete, [(owner, other), (other, owner)]))
    assert results.count(True) == 1
    with sessions() as session:
        assert session.query(UserORM).filter_by(role="admin").count() == 1


def test_failed_epoch_write_rolls_back_role_change(management_db, monkeypatch):
    auth, service, sessions, owner = management_db
    service.create_user(owner, 'another_admin', PASSWORD, 'admin')
    other = auth.authenticate('another_admin', PASSWORD)
    def fail(*args, **kwargs): raise SQLAlchemyError('revocation write failed')
    with monkeypatch.context() as patch:
        patch.setattr(SettingsRepository, 'set_setting', fail)
        with pytest.raises(AuthStorageError): service.reset_password(owner, other.user_id, NEW_PASSWORD)
    assert auth.authenticate('another_admin', PASSWORD).role == 'admin'
    auth.validate_session(owner, 'settings')
    auth.validate_session(other, 'radar')


def test_active_processing_blocks_settings_and_logout_revokes_token(management_db):
    auth, _, _, owner = management_db
    service = AdminService(auth, processing_active=lambda: True)
    with pytest.raises(ValueError, match="Aktif"):
        service.save_configuration(owner, project_configuration())
    auth.revoke(owner)
    with pytest.raises(SessionExpiredError):
        service.list_users(owner)
