from datetime import datetime

import sqlalchemy as db
from sqlalchemy.orm import relationship

from src.database.connection import Base


class UserORM(Base):
    __tablename__ = "users"
    username = db.Column(db.String, unique=True, nullable=False)
    id = db.Column(db.Integer, primary_key=True)
    password_hash = db.Column(db.String, nullable=False)
    role = db.Column(db.String, nullable=False, default="operator")


class VideoORM(Base):
    __tablename__ = "videos"
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String, nullable=False)
    upload_date = db.Column(db.DateTime, nullable=False, default=datetime.now)


class VehicleORM(Base):
    __tablename__ = "vehicles"
    id = db.Column(db.Integer, primary_key=True)
    video_id = db.Column(db.Integer, db.ForeignKey("videos.id"), nullable=True, index=True)
    track_id = db.Column(db.Integer, index=True)
    vehicle_type = db.Column(db.String, nullable=False, default="Vehicle")
    plate_number = db.Column(db.String, index=True)
    violations = relationship("ViolationORM", back_populates="vehicle")


class ViolationORM(Base):
    __tablename__ = "violations"
    id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(db.Integer, db.ForeignKey("vehicles.id"), nullable=False, index=True)
    speed = db.Column(db.Float, nullable=False, default=0.0)
    speed_limit = db.Column(db.Float)
    fine_amount = db.Column(db.Float)
    evidence_image_path = db.Column(db.String, index=True)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.now, index=True)
    penalty_points = db.Column(db.Integer, nullable=False, default=0)
    vehicle = relationship("VehicleORM", back_populates="violations")


class SystemSettingsORM(Base):
    __tablename__ = "system_settings"
    id = db.Column(db.Integer, primary_key=True)
    setting_key = db.Column(db.String, unique=True, nullable=False)
    setting_value = db.Column(db.String, nullable=False)



