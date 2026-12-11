"""Local authentication using the existing repository, ORM and bcrypt helpers."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from secrets import token_urlsafe
from threading import Lock

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database.connection import SessionLocal, init_db
from src.database.models import UserORM
from src.database.repository import UserRepository, SettingsRepository


class AuthenticationError(ValueError):
    pass


class FirstAdminExistsError(PermissionError):
    pass


class AuthStorageError(RuntimeError):
    pass


class SessionExpiredError(PermissionError):
    pass


SESSION_EPOCH_KEY = "auth.session_epoch"


def validate_password(password: str) -> None:
    if (not isinstance(password, str) or len(password) < 12 or password.isspace()
            or len(password.encode("utf-8")) > 72):
        raise AuthenticationError("Şifre en az 12 karakter, en çok 72 UTF-8 baytı olmalıdır.")


def validate_username(username: str) -> str:
    if not isinstance(username, str) or not 3 <= len(username.strip()) <= 64:
        raise AuthenticationError("Kullanıcı adı 3–64 karakter olmalıdır.")
    username = username.strip()
    if any(character.isspace() or not character.isprintable() for character in username):
        raise AuthenticationError("Kullanıcı adı boşluk veya kontrol karakteri içeremez.")
    return username


_PERMISSIONS = {
    "admin": frozenset({"radar", "calibration", "violations", "reports", "settings", "users"}),
}


@dataclass(frozen=True)
class UserIdentity:
    user_id: int
    username: str
    role: str
    session_epoch: str | None = field(default=None, compare=False, repr=False)
    session_token: str | None = field(default=None, compare=False, repr=False)

    def can(self, permission: str) -> bool:
        """Role hint only; service entry points also validate the live session."""
        return permission in _PERMISSIONS.get(self.role, frozenset())


def require_permission(identity: UserIdentity | None, permission: str) -> None:
    if identity is None or not identity.can(permission):
        raise PermissionError("Bu işlem için yetkiniz yok.")


class AuthService:
    def __init__(self, session_factory: Callable = SessionLocal,
                 initializer: Callable = init_db) -> None:
        self._session_factory = session_factory
        self._initializer = initializer
        self._issued_sessions = {}
        self._session_lock = Lock()

    def initialize(self) -> None:
        try:
            self._initializer()
        except SQLAlchemyError:
            raise AuthStorageError("Veritabanı başlatılamadı. Dosya yolunu ve erişim izinlerini kontrol edin.") from None

    @contextmanager
    def session_scope(self):
        session = self.create_session()
        try:
            yield session
        except SQLAlchemyError:
            session.rollback()
            # Never expose SQL parameters or credential material in the UI.
            raise AuthStorageError("Kullanıcı veritabanına erişilemedi. Lütfen tekrar deneyin.") from None
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    _session = session_scope  # Preserve the previous internal call sites.

    def create_session(self):
        """Create, never share, a session for observers with their own lifecycle."""
        return self._session_factory()

    def needs_initial_admin(self) -> bool:
        with self._session() as session:
            return session.query(UserORM.id).first() is None

    def ensure_demo_admin(self) -> bool:
        """FIX-RELEASE-01: bootstrap an empty DB only, never rotate an existing password."""
        from cezai.ui.demo_account import DEMO_USERNAME, DEMO_PASSWORD_HASH
        with self.session_scope() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            if session.query(UserORM.id).first() is not None:
                return False
            session.add(UserORM(username=DEMO_USERNAME, password_hash=DEMO_PASSWORD_HASH, role='admin'))
            session.commit()
            return True

    def _identity(self, user: UserORM, session) -> UserIdentity:
        epoch = SettingsRepository(session).get_setting(SESSION_EPOCH_KEY, "0")
        identity = UserIdentity(user.id, user.username, user.role, epoch, token_urlsafe(32))
        with self._session_lock:
            self._issued_sessions[identity.session_token] = identity
        return identity

    def revoke(self, identity: UserIdentity | None) -> None:
        if identity is not None:
            with self._session_lock:
                self._issued_sessions.pop(identity.session_token, None)

    def validate_in_session(self, session, identity: UserIdentity | None, permission: str) -> None:
        require_permission(identity, permission)
        with self._session_lock:
            issued = self._issued_sessions.get(identity.session_token)
        user = UserRepository(session).get_by_id(identity.user_id)
        epoch = SettingsRepository(session).get_setting(SESSION_EPOCH_KEY, "0")
        if (issued is None or issued is not identity or user is None
                or user.username != identity.username or user.role != identity.role
                or epoch != identity.session_epoch):
            self.revoke(identity)
            raise SessionExpiredError("Oturum yetkileri değişti veya oturum kapandı. Yeniden giriş yapın.")

    def validate_session(self, identity: UserIdentity | None, permission: str) -> None:
        with self.session_scope() as session:
            self.validate_in_session(session, identity, permission)

    def authenticate(self, username: str, password: str) -> UserIdentity:
        if not isinstance(username, str) or not isinstance(password, str):
            raise AuthenticationError("Kullanıcı adı veya şifre hatalı.")
        if not username.strip() or not password or len(password.encode("utf-8")) > 72:
            raise AuthenticationError("Kullanıcı adı veya şifre hatalı.")
        with self._session() as session:
            try:
                user = UserRepository(session).authenticate(username.strip(), password)
            except ValueError:  # Invalid stored bcrypt data must not escape a Qt slot.
                raise AuthenticationError("Kullanıcı adı veya şifre hatalı.") from None
            if user is None:
                raise AuthenticationError("Kullanıcı adı veya şifre hatalı.")
            if user.role not in _PERMISSIONS:
                raise AuthenticationError("Hesabın rolü desteklenmiyor. Sistem yöneticisine başvurun.")
            return self._identity(user, session)  # No live ORM/session object leaves this method.

    def create_first_admin(self, username: str, password: str) -> UserIdentity:
        username = validate_username(username)
        validate_password(password)
        with self._session() as session:
            if session.get_bind().dialect.name != "sqlite":
                raise AuthStorageError("İlk kurulum bu aşamada yalnızca SQLite ile destekleniyor.")
            # Serialize empty-table check and existing repository's committed insert.
            # BEGIN IMMEDIATE prevents two application instances bootstrapping together.
            session.execute(text("BEGIN IMMEDIATE"))
            if session.query(UserORM.id).first() is not None:
                raise FirstAdminExistsError("İlk yönetici kurulumu kapalı: sistemde zaten kullanıcı var.")
            user = UserRepository(session).create_user(username, password, role="admin")
            return self._identity(user, session)
