from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from cezai.ui.auth import (
    AuthService, AuthenticationError, AuthStorageError, FirstAdminExistsError, UserIdentity, require_permission,
)
from src.database.connection import init_db
from src.database.models import UserORM
from src.database.repository import UserRepository
from src.database.security import verify_password


PASSWORD = "Test-icin-uzun-parola!"


@pytest.fixture
def auth_db(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "isolated_users.db"),
                           connect_args={"check_same_thread": False})
    sessions = sessionmaker(bind=engine)
    service = AuthService(sessions, lambda: init_db(bind=engine))
    service.initialize()
    yield service, sessions
    engine.dispose()


def test_first_admin_uses_existing_repository_and_hash(auth_db):
    service, sessions = auth_db
    assert service.needs_initial_admin()
    identity = service.create_first_admin("owner", PASSWORD)
    assert identity.role == "admin" and identity.username == "owner"
    assert not service.needs_initial_admin()
    with sessions() as session:
        user = session.query(UserORM).one()
        assert user.password_hash != PASSWORD
        assert verify_password(PASSWORD, user.password_hash)
    assert service.authenticate("owner", PASSWORD) == identity


@pytest.mark.parametrize("username,password", [("owner", "wrong"), ("missing", PASSWORD)])
def test_wrong_password_and_missing_user_have_same_message(auth_db, username, password):
    service, _ = auth_db
    service.create_first_admin("owner", PASSWORD)
    with pytest.raises(AuthenticationError, match="Kullanıcı adı veya şifre hatalı"):
        service.authenticate(username, password)


def test_existing_operator_also_blocks_first_admin_creation(auth_db):
    service, sessions = auth_db
    with sessions() as session:
        UserRepository(session).create_user("operator1", PASSWORD)
    assert not service.needs_initial_admin()
    with pytest.raises(FirstAdminExistsError):
        service.create_first_admin("new_admin", PASSWORD)
    with sessions() as session:
        assert session.query(UserORM).count() == 1
    with pytest.raises(AuthenticationError, match="rolü desteklenmiyor"):
        service.authenticate("operator1", PASSWORD)


def test_concurrent_setup_creates_only_one_admin(auth_db):
    service, sessions = auth_db
    barrier = Barrier(2)
    def create(name):
        barrier.wait()
        try:
            return service.create_first_admin(name, PASSWORD)
        except FirstAdminExistsError:
            return None
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(create, ["first_owner", "second_owner"]))
    assert sum(result is not None for result in results) == 1
    with sessions() as session:
        assert session.query(UserORM).count() == 1


@pytest.mark.parametrize("username,password", [("ab", PASSWORD), ("bad user", PASSWORD),
    ("user", "short"), ("user", " " * 12), ("user", "ü" * 37)])
def test_invalid_initial_credentials_create_no_user(auth_db, username, password):
    service, _ = auth_db
    with pytest.raises(AuthenticationError):
        service.create_first_admin(username, password)
    assert service.needs_initial_admin()


@pytest.mark.parametrize("role", ["admin", "operator", "ADMIN", "unknown"])
def test_permission_matrix_defaults_to_denial(role):
    identity = UserIdentity(1, "test_user", role)
    assert identity.can("radar") is (role == "admin")
    assert identity.can("calibration") is (role == "admin")
    assert identity.can("reports") is (role == "admin")
    assert identity.can("violations") is (role == "admin")
    assert identity.can("settings") is (role == "admin")
    assert identity.can("users") is (role == "admin")
    assert not identity.can("undefined_permission")
    if role != "admin":
        with pytest.raises(PermissionError):
            require_permission(identity, "users")


def test_unauthenticated_access_is_denied():
    with pytest.raises(PermissionError):
        require_permission(None, "radar")


def test_unknown_database_role_cannot_login(auth_db):
    service, sessions = auth_db
    with sessions() as session:
        UserRepository(session).create_user("unknown_user", PASSWORD, role="unknown")
    with pytest.raises(AuthenticationError, match="rolü desteklenmiyor"):
        service.authenticate("unknown_user", PASSWORD)


def test_authentication_sessions_are_closed_before_return(auth_db):
    service, sessions = auth_db
    service.create_first_admin("owner", PASSWORD)
    opened = []
    def factory():
        session = sessions()
        original_close = session.close
        closed = []
        def close():
            closed.append(True)
            original_close()
        session.close = close
        opened.append(closed)
        return session
    checked = AuthService(factory)
    assert checked.authenticate("owner", PASSWORD).user_id > 0
    with pytest.raises(AuthenticationError):
        checked.authenticate("owner", "wrong")
    assert opened == [[True], [True]]


def test_initialization_is_idempotent_and_storage_failures_are_sanitized(auth_db):
    service, sessions = auth_db
    service.create_first_admin("owner", PASSWORD)
    service.initialize()
    assert service.authenticate("owner", PASSWORD).role == "admin"
    with sessions() as session:
        session.execute(text("DROP TABLE users"))
        session.commit()
    with pytest.raises(AuthStorageError) as caught:
        service.authenticate("owner", PASSWORD)
    assert PASSWORD not in str(caught.value)
    assert "SELECT" not in str(caught.value)
