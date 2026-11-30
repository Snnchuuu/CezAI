import sqlalchemy as db
from src.database.connection import Base
from datetime import datetime
from sqlalchemy.orm import relationship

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
    video_id = db.Column(db.Integer, db.ForeignKey("videos.id"), nullable=True)
    track_id = db.Column(db.Integer)
    vehicle_type = db.Column(db.String, nullable=False, default="Vehicle")
    plate_number = db.Column(db.String)
    violations = relationship("ViolationORM", back_populates="vehicle")


class ViolationORM(Base):
    __tablename__ = "violations"
    id = db.Column(db.Integer, primary_key=True)
    speed = db.Column(db.Integer, nullable=False, default=0)
    speed_limit = db.Column(db.Integer)
    fine_amount = db.Column(db.Integer)
    evidence_image_path = db.Column(db.String)
    timestamp = db.Column(db.String)



