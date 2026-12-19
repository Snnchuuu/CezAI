"""Core observer classes for the CezAI library.

This module provides these concrete observations to the CezAI project:

ViolationEvent: Data transfer object encapsulating speed violation details.
ViolationSubject: Concrete subject managing and broadcasting to observers.
ConsoleAlertObserver: Formatted terminal alerts for speed violations.
DatabaseLoggingObserver: Persists violation records into SQLAlchemy models.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import numpy as np

from cezai.core.interfaces import IViolationObserver, IViolationSubject
from src.database.connection import SessionLocal
from src.database.repository import SqlAlchemyViolationRepository

@dataclass
class ViolationEvent:
    track_id: int
    vehicle_type: str
    speed: float
    speed_limit: float
    fine_amount: float
    penalty_points: int = 0
    video_id: Optional[int] = None
    license_plate: Optional[str] = None
    evidence_frame: Optional[np.ndarray] = None  # Optional frame capturing the violation, useful for evidence or logging.
    evidence_frame_path: Optional[str] = None  # Optional path to the saved evidence frame, useful for referencing the stored image.
    timestamp: datetime = field(default_factory=datetime.now)  #Using default_factory to set the timestamp to the current time when a ViolationEvent is created.
    database_record_id: Optional[int] = None  # Set only after repository commit succeeds.

    @property
    def speed_excess(self) -> float:
        """Calculates the speed excess over the speed limit."""
        return max(0.0, self.speed - self.speed_limit)

    @property
    def speed_excess_percentage(self) -> float:
        """Calculates the percentage of speed excess over the speed limit."""
        if self.speed_limit > 0:
            return (self.speed_excess / self.speed_limit) * 100.0
        return 0.0


class ViolationSubject(IViolationSubject):

    """Concrete implementation of the IViolationSubject interface.

    This class manages a list of observers and notifies them when a violation event occurs.
    """

    def __init__(self):
        self.observers: list[IViolationObserver] = []  # List to hold attached observers.

    def attach(self, observer: IViolationObserver) -> None:
        """Attach an observer to the subject."""
        if observer not in self.observers:
            self.observers.append(observer)

    def detach(self, observer: IViolationObserver) -> None:
        """Detach an observer from the subject."""
        if observer in self.observers:
            self.observers.remove(observer)

    def notify(self, violation: ViolationEvent) -> None:
        """Notify all attached observers of a violation."""
        for observer in self.observers:
            observer.on_violation(violation)

    def notify_plate_confirmed(self, video_id: Optional[int], track_id: int, license_plate: str) -> None:
        """Notify observers when a track logged without a plate later confirms a valid plate."""
        for observer in self.observers:
            handler = getattr(observer, "on_plate_confirmed", None)
            if callable(handler):
                handler(video_id, track_id, license_plate)


class ConsoleAlertObserver(IViolationObserver):
    """Concrete implementation of the IViolationObserver interface.

    This observer prints formatted alerts to the console when notified of a violation.
    """

    def on_violation(self, violation: ViolationEvent) -> None:
        """Prints a formatted alert to the console when a violation is detected."""
        print(f"[ALERT] Violation Detected!")
        print(f"Track ID: {violation.track_id}")
        print(f"Vehicle Type: {violation.vehicle_type}")
        print(f"Speed: {violation.speed:.2f} km/h")
        print(f"Speed Limit: {violation.speed_limit:.2f} km/h")
        print(f"Speed Excess: {violation.speed_excess:.2f} km/h ({violation.speed_excess_percentage:.2f}%)")
        print(f"Fine Amount: ${violation.fine_amount:.2f}")
        print(f"Penalty Points: {violation.penalty_points}")
        if violation.license_plate:
            print(f"License Plate: {violation.license_plate}")
        print(f"Timestamp: {violation.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        if violation.evidence_frame_path:
            print(f"Evidence Frame Path: {violation.evidence_frame_path}")
        print("-" * 50)


class DatabaseLoggingObserver(IViolationObserver):
    """Concrete implementation of the IViolationObserver interface.

    This observer logs violation events into a database using SQLAlchemy models.
    """
    """Logs the violation event into the database."""

    def __init__(self, session_factory=None, authorize=None):
        # Optional injection keeps sessions thread-local and supports isolated tests.
        self._session_factory = session_factory
        self._authorize = authorize

    def on_violation(self, violation: ViolationEvent) -> None:
        """Logs the violation event into the database."""
        db = SessionLocal() if self._session_factory is None else self._session_factory()
        primary_error = None
        try:
            if self._authorize is not None:
                self._authorize(db)
            repo = SqlAlchemyViolationRepository(db)
            record = repo.add_violation(
                track_id=violation.track_id,
                    vehicle_type=violation.vehicle_type,
                    plate_number=violation.license_plate,
                    speed=violation.speed,
                    speed_limit=violation.speed_limit,
                    fine_amount=violation.fine_amount,
                    penalty_points=violation.penalty_points,
                    evidence_image_path=violation.evidence_frame_path,
                    video_id=violation.video_id,
                    timestamp=violation.timestamp,
            )
            violation.database_record_id = record.id
        except Exception as error:
            primary_error = error
            try:
                db.rollback()
            except Exception as cleanup:
                error.add_note(f"Database rollback also failed: {cleanup!r}")
            raise
        finally:
            try:
                db.close()
            except Exception as cleanup:
                if primary_error is None:
                    raise
                primary_error.add_note(f"Database close also failed: {cleanup!r}")

    def on_plate_confirmed(self, video_id: Optional[int], track_id: int, license_plate: str) -> None:
        """Backfills the confirmed plate_number for a vehicle previously logged as None."""
        db = SessionLocal() if self._session_factory is None else self._session_factory()
        try:
            if self._authorize is not None:
                self._authorize(db)
            SqlAlchemyViolationRepository(db).update_vehicle_plate(
                track_id=track_id, plate_number=license_plate, video_id=video_id,
            )
        except Exception:
            try:
                db.rollback()
            except Exception:
                pass
            raise
        finally:
            db.close()



