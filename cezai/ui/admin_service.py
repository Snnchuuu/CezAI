"""Authorized management transactions over the existing repositories."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import json
from secrets import token_urlsafe
from types import MappingProxyType

from sqlalchemy import text

from cezai.core.vehicle_factory import VehicleFactory
from cezai.penalty.policy import PenaltyPolicy, PenaltyTier, project_highway_policy
from cezai.penalty.strategies import HighwayPenaltyStrategy
from cezai.ui.auth import (
    AuthService, SESSION_EPOCH_KEY, UserIdentity, require_permission,
    validate_password, validate_username,
)
from src.database.models import UserORM
from src.database.repository import SettingsRepository, UserRepository


CONFIGURATION_KEY = "analysis.configuration.v1"
VEHICLE_NAMES = {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}


@dataclass(frozen=True)
class AnalysisConfiguration:
    speed_limits: Mapping[str, float]
    penalty_policy: PenaltyPolicy

    def __post_init__(self) -> None:
        if set(self.speed_limits) != set(VEHICLE_NAMES):
            raise ValueError("Dört araç türünün hız limiti tanımlanmalıdır.")
        limits = {}
        for name, value in self.speed_limits.items():
            try:
                limits[name] = VehicleFactory.create_vehicle(name, 0, value).get_speed_limit()
            except OverflowError:
                raise ValueError("Hız limiti desteklenen sayı aralığının dışında.") from None
        if not isinstance(self.penalty_policy, PenaltyPolicy):
            raise TypeError("Geçerli bir PenaltyPolicy gerekiyor.")
        object.__setattr__(self, "speed_limits", MappingProxyType(limits))

    def pipeline_options(self) -> dict:
        """New session snapshot; never mutate an already running pipeline."""
        return {"speed_limits": dict(self.speed_limits),
                "strategy": HighwayPenaltyStrategy(self.penalty_policy)}

    def to_json(self) -> str:
        return json.dumps({"schema_version": 1, "speed_limits": dict(self.speed_limits),
                           "tiers": [dict(min_excess_percentage=t.min_excess_percentage,
                                          fine_amount=t.fine_amount, penalty_points=t.penalty_points,
                                          lower_bound_inclusive=t.lower_bound_inclusive)
                                     for t in self.penalty_policy.tiers]}, allow_nan=False)

    @classmethod
    def from_json(cls, value: str):
        try:
            data = json.loads(value)
            if data["schema_version"] != 1:
                raise ValueError("Desteklenmeyen ayar sürümü.")
            return cls(data["speed_limits"], PenaltyPolicy(tuple(PenaltyTier(**tier) for tier in data["tiers"])))
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError("Kayıtlı analiz ayarları geçersiz; yönetici tarafından düzeltilmeli.") from error


def project_configuration() -> AnalysisConfiguration:
    # Proposal.docx planned classes: Car 140, Truck 90, Bus/Motorcycle 100.
    # Project starting values only, NOT a current legal tariff or road approval.
    return AnalysisConfiguration({"car": 140, "truck": 90, "bus": 100, "motorcycle": 100},
                                 project_highway_policy())


def _processing_active() -> bool:
    from cezai.ui.workers import VideoSession
    return VideoSession.has_active_session()


class AdminService:
    def __init__(self, auth: AuthService, processing_active=_processing_active) -> None:
        self.auth, self._processing_active = auth, processing_active

    @contextmanager
    def _transaction(self, actor: UserIdentity, permission: str, *, write: bool = False):
        require_permission(actor, permission)
        with self.auth.session_scope() as session:
            if write:
                if session.get_bind().dialect.name != "sqlite":
                    raise ValueError("Yönetim yazma işlemleri bu aşamada SQLite gerektirir.")
                # Serialize authorization, admin-count checks, writes and revocation.
                session.execute(text("BEGIN IMMEDIATE"))
            self.auth.validate_in_session(session, actor, permission)
            yield session
            if write:
                session.commit()

    def load_configuration(self, actor: UserIdentity, *, require_saved: bool = False) -> AnalysisConfiguration:
        # Operators may read a snapshot for analysis, but may never save settings.
        with self._transaction(actor, "radar") as session:
            value = SettingsRepository(session).get_setting(CONFIGURATION_KEY)
            if value is None and require_saved:
                raise ValueError("Gerçek analizden önce yönetici sistem ayarlarını kaydetmelidir.")
            return project_configuration() if value is None else AnalysisConfiguration.from_json(value)

    def save_configuration(self, actor: UserIdentity, configuration: AnalysisConfiguration) -> None:
        with self._transaction(actor, "settings", write=True) as session:
            if self._processing_active():
                raise ValueError("Aktif analiz/önizleme sırasında sistem ayarları değiştirilemez.")
            if not isinstance(configuration, AnalysisConfiguration):
                raise TypeError("Geçerli analiz yapılandırması gerekiyor.")
            # One versioned JSON row makes all limits and tiers an atomic unit.
            SettingsRepository(session).set_setting(CONFIGURATION_KEY, configuration.to_json(), commit=False)

    def list_users(self, actor: UserIdentity) -> tuple[UserIdentity, ...]:
        with self._transaction(actor, "users") as session:
            return tuple(UserIdentity(user.id, user.username, user.role)
                         for user in UserRepository(session).list_users())

    def create_user(self, actor: UserIdentity, username: str, password: str, role: str) -> None:
        with self._transaction(actor, "users", write=True) as session:
            username = validate_username(username)
            validate_password(password)
            self._validate_role(role)
            UserRepository(session).create_user(username, password, role, commit=False)

    @staticmethod
    def _validate_role(role: str) -> None:
        if role != "admin":
            raise ValueError("Bu yerel demo yalnızca Admin rolünü destekler.")

    @staticmethod
    def _target(session, user_id: int):
        if isinstance(user_id, bool) or not isinstance(user_id, int):
            raise ValueError("Geçerli kullanıcı kimliği gerekiyor.")
        user = UserRepository(session).get_by_id(user_id)
        if user is None:
            raise ValueError("Kullanıcı bulunamadı.")
        return user

    @staticmethod
    def _protect_admin(session, actor, target) -> None:
        if target.role == "admin" and session.query(UserORM).filter_by(role="admin").count() <= 1:
            raise ValueError("Son yönetici silinemez veya Operator rolüne düşürülemez.")
        if target.id == actor.user_id:
            raise ValueError("Aktif yönetici kendi hesabını silemez veya yetkisini kaldıramaz.")

    @staticmethod
    def _invalidate_sessions(session) -> None:
        SettingsRepository(session).set_setting(SESSION_EPOCH_KEY, token_urlsafe(32), commit=False)

    def change_role(self, actor: UserIdentity, user_id: int, role: str) -> None:
        self.auth.validate_session(actor, 'users')
        raise ValueError('Admin-only demo sürümünde rol değiştirme kapalıdır.')

    def reset_password(self, actor: UserIdentity, user_id: int, password: str) -> None:
        with self._transaction(actor, "users", write=True) as session:
            self._target(session, user_id)
            validate_password(password)
            UserRepository(session).reset_password(user_id, password, commit=False)
            self._invalidate_sessions(session)

    def delete_user(self, actor: UserIdentity, user_id: int) -> None:
        with self._transaction(actor, "users", write=True) as session:
            target = self._target(session, user_id)
            self._protect_admin(session, actor, target)
            UserRepository(session).delete_user(user_id, commit=False)
            self._invalidate_sessions(session)
