from datetime import datetime

from src.database.models import SystemSettingsORM, UserORM, VehicleORM, ViolationORM
from src.database.security import hash_password, verify_password


class UserRepository:
    def __init__(self, session):
        self.session = session

    def create_user(self, username: str, plain_password: str, role: str = "operator"):
        existing = self.session.query(UserORM).filter_by(username=username).first()
        if existing:
            raise ValueError(f"'{username}' kullanıcı adı zaten kayıtlı.")

        password_hashed = hash_password(plain_password)
        user = UserORM(username=username, password_hash=password_hashed, role=role)

        self.session.add(user)
        self.session.commit()
        self.session.refresh(user)
        return user

    def authenticate(self, username: str, plain_password: str):
        user = self.session.query(UserORM).filter_by(username=username).first()
        if not user:
            return None

        if verify_password(plain_password, user.password_hash):
            return user
        return None


class SqlAlchemyViolationRepository:
    def __init__(self, session):
        self.session = session

    def add_violation(
        self,
        track_id: int,
        vehicle_type: str,
        plate_number: str,
        speed: float,
        speed_limit: float,
        fine_amount: float,
        penalty_points: int,
        evidence_image_path: str | None = None,
        video_id: int | None = None,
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
            timestamp=datetime.now(),
        )

        self.session.add(violation)
        self.session.commit()
        self.session.refresh(violation)
        return violation

    def get_all_violations(self):
        return (
            self.session.query(ViolationORM)
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )

    def get_by_plate(self, plate_number: str):
        return (
            self.session.query(ViolationORM)
            .join(VehicleORM)
            .filter(VehicleORM.plate_number.ilike(f"%{plate_number}%"))
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )

    def get_by_date_range(self, start_date: datetime, end_date: datetime):
        return (
            self.session.query(ViolationORM)
            .filter(ViolationORM.timestamp >= start_date, ViolationORM.timestamp <= end_date)
            .order_by(ViolationORM.timestamp.desc())
            .all()
        )


class SettingsRepository:
    def __init__(self, session):
        self.session = session

    def get_setting(self, key: str, default=None):
        setting = self.session.query(SystemSettingsORM).filter_by(setting_key=key).first()
        return setting.setting_value if setting else default

    def set_setting(self, key: str, value: str):
        setting = self.session.query(SystemSettingsORM).filter_by(setting_key=key).first()
        if setting:
            setting.setting_value = str(value)
        else:
            setting = SystemSettingsORM(setting_key=key, setting_value=str(value))
            self.session.add(setting)

        self.session.commit()
        self.session.refresh(setting)
        return setting
