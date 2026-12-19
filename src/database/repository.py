from datetime import datetime

from sqlalchemy.orm import contains_eager, joinedload

from src.database.models import SystemSettingsORM, UserORM, VehicleORM, VideoORM, ViolationORM
from src.database.security import hash_password, verify_password


class UserRepository:
    def __init__(self, session):
        self.session = session

    def create_user(self, username: str, plain_password: str, role: str = "operator", *, commit: bool = True):
        existing = self.session.query(UserORM).filter_by(username=username).first()
        if existing:
            raise ValueError(f"'{username}' kullanıcı adı zaten kayıtlı.")

        password_hashed = hash_password(plain_password)
        user = UserORM(username=username, password_hash=password_hashed, role=role)

        self.session.add(user)
        # Management services can include this write in one authorized transaction.
        self.session.commit() if commit else self.session.flush()
        self.session.refresh(user)
        return user

    def authenticate(self, username: str, plain_password: str):
        user = self.session.query(UserORM).filter_by(username=username).first()
        if not user:
            return None

        if verify_password(plain_password, user.password_hash):
            return user
        return None

    # Management CRUD supports service-authorized, caller-owned transactions.
    def list_users(self):
        return self.session.query(UserORM).order_by(UserORM.username).all()

    def get_by_id(self, user_id: int):
        return self.session.get(UserORM, user_id)

    def update_role(self, user_id: int, role: str, *, commit: bool = True):
        user = self.get_by_id(user_id)
        if user is None:
            raise ValueError("Kullanıcı bulunamadı.")
        if role not in {"admin", "operator"}:
            raise ValueError("Geçersiz kullanıcı rolü.")
        user.role = role
        self.session.commit() if commit else self.session.flush()
        return user

    def reset_password(self, user_id: int, password: str, *, commit: bool = True):
        user = self.get_by_id(user_id)
        if user is None:
            raise ValueError("Kullanıcı bulunamadı.")
        user.password_hash = hash_password(password)
        self.session.commit() if commit else self.session.flush()

    def delete_user(self, user_id: int, *, commit: bool = True):
        user = self.get_by_id(user_id)
        if user is None:
            raise ValueError("Kullanıcı bulunamadı.")
        self.session.delete(user)
        self.session.commit() if commit else self.session.flush()


class VideoRepository:
    """One video row per analysis attempt; repeated filenames are intentional."""

    def __init__(self, session):
        self.session = session

    def create_video(self, filename: str, *, commit: bool = True):
        video = VideoORM(filename=filename)
        self.session.add(video)
        self.session.commit() if commit else self.session.flush()
        self.session.refresh(video)
        return video

    def get_by_id(self, video_id: int):
        return self.session.get(VideoORM, video_id)


class SqlAlchemyViolationRepository:
    def __init__(self, session):
        self.session = session

    def add_violation(
        self,
        track_id: int,
        vehicle_type: str,
        plate_number: str | None,
        speed: float,
        speed_limit: float,
        fine_amount: float,
        penalty_points: int,
        evidence_image_path: str | None = None,
        video_id: int | None = None,
        timestamp: datetime | None = None,
    ):
        # 1. Önce araç veritabanında var mı kontrol et, yoksa oluştur
        vehicle = (
            self.session.query(VehicleORM)
            .filter_by(track_id=track_id, video_id=video_id)
            .first()
        )

        if not vehicle:
            vehicle = VehicleORM(
                track_id=track_id,
                vehicle_type=vehicle_type,
                plate_number=plate_number,
                video_id=video_id,
            )
            self.session.add(vehicle)
            self.session.flush()  
        else:
            
            if plate_number and not vehicle.plate_number:
                vehicle.plate_number = plate_number

       
        violation = ViolationORM(
            vehicle_id=vehicle.id,
            speed=speed,
            speed_limit=speed_limit,
            fine_amount=fine_amount,
            penalty_points=penalty_points,
            evidence_image_path=evidence_image_path,
            # Keep event time when supplied; preserve legacy call behavior.
            timestamp=timestamp if timestamp is not None else datetime.now(),
        )

        self.session.add(violation)
        self.session.commit()
        self.session.refresh(violation)
        return violation

    def update_vehicle_plate(self, track_id: int, plate_number: str, video_id: int | None = None) -> bool:
        """Backfill plate_number for a tracked vehicle whose plate confirmed after violation logging.

        Never overwrites an already-populated plate; only fills empty (None) records.
        """
        if not plate_number:
            return False
        vehicle = (
            self.session.query(VehicleORM)
            .filter(VehicleORM.track_id == track_id, VehicleORM.video_id == video_id)
            .first()
        )
        if vehicle is None or vehicle.plate_number:
            return False
        vehicle.plate_number = plate_number
        self.session.commit()
        return True

    def get_all_violations(self):
        return (
            self.session.query(ViolationORM)
            .options(joinedload(ViolationORM.vehicle))
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )

    def get_by_plate(self, plate_number: str):
        return (
            self.session.query(ViolationORM)
            .join(VehicleORM)
            .options(contains_eager(ViolationORM.vehicle))
            .filter(VehicleORM.plate_number.ilike(f"%{plate_number}%"))
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )

    def get_by_date_range(self, start_date: datetime, end_date: datetime):
        return (
            self.session.query(ViolationORM)
            .options(joinedload(ViolationORM.vehicle))
            .filter(ViolationORM.timestamp >= start_date, ViolationORM.timestamp <= end_date)
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )

    def search_violations(self, plate_number="", start_date=None, end_date=None, *, limit=500):
        """Combined archive filters, bounded at the database query level."""
        query = (self.session.query(ViolationORM).join(VehicleORM)
                 .options(contains_eager(ViolationORM.vehicle)))
        if plate_number:
            query = query.filter(VehicleORM.plate_number.ilike(f"%{plate_number}%"))
        if start_date is not None:
            query = query.filter(ViolationORM.timestamp >= start_date)
        if end_date is not None:
            query = query.filter(ViolationORM.timestamp <= end_date)
        return query.order_by(ViolationORM.timestamp.desc(), ViolationORM.id.desc()).limit(limit).all()

    def get_by_evidence_path(self, path: str):
        # Reconcile only files created by the current run, including ambiguous commits.
        return self.session.query(ViolationORM).filter_by(evidence_image_path=path).first()


class SettingsRepository:
    def __init__(self, session):
        self.session = session

    def get_setting(self, key: str, default=None):
        setting = self.session.query(SystemSettingsORM).filter_by(setting_key=key).first()
        return setting.setting_value if setting else default

    def set_setting(self, key: str, value: str, *, commit: bool = True):
        setting = self.session.query(SystemSettingsORM).filter_by(setting_key=key).first()
        if setting:
            setting.setting_value = str(value)
        else:
            setting = SystemSettingsORM(setting_key=key, setting_value=str(value))
            self.session.add(setting)

        # Optional deferred commit keeps settings and session revocation atomic.
        self.session.commit() if commit else self.session.flush()
        self.session.refresh(setting)
        return setting
