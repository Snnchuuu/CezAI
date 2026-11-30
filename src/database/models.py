import sqlalchemy as db
from src.database.connection import Base
from datetime import datetime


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
    upload_date = db.Column(db.String, nullable=False, default=datetime.now)


class VehicleORM(Base):
    __tablename__ = "vehicles"
    id = db.Column(db.Integer, primary_key=True)
    track_id = db.Column(db.Integer, unique=True)
    vehicle_type = db.Column(db.String, nullable=False, default="Vehicle")
    plate_number = db.Column(db.String, unique=True)


class ViolationORM(Base):
    __tablename__ = "violations"
    id = db.Column(db.Integer, primary_key=True)
    track_id = db.Column(db.Integer, nullable=False)
    vehicle_type = db.Column(db.String, nullable=False)
    speed = db.Column(db.Float, nullable=False, default=0.0)
    speed_limit = db.Column(db.Float)
    fine_amount = db.Column(db.Float)
    license_plate = db.Column(db.String)
    evidence_image_path = db.Column(db.String)
    timestamp = db.Column(db.DateTime, nullable=False)

"""Added a new table to the database schema to store violation records. The ViolationORM class represents the violations table, which includes columns for 
track ID, vehicle type, speed, speed limit, fine amount, license plate, evidence image path, and timestamp. This allows for structured storage and retrieval of violation data in the database."""

