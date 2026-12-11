"""Read detached archive snapshots through the existing violation repository."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from sqlalchemy import text
from src.database.models import ViolationORM, VehicleORM, VideoORM, SystemSettingsORM
from cezai.ui.activity import archive_operation
from cezai.ui.plate_review import REVIEW_KEY, VIDEO_KEY

from src.database.repository import SqlAlchemyViolationRepository, VideoRepository
from cezai.ui.plate_review import review_status


@dataclass(frozen=True)
class ArchivedViolation:
    record_id: int
    timestamp: datetime
    video_id: int | None
    video_filename: str
    vehicle_type: str
    track_id: int
    license_plate: str | None
    speed: float
    speed_limit: float
    fine_amount: float
    penalty_points: int
    evidence_path: str | None
    plate_review_status: str = 'legacy'
    plate_candidate: str | None = None


class ArchiveService:
    def __init__(self, auth, evidence_store=None) -> None:
        self.auth = auth
        self.evidence_store = evidence_store

    def delete(self, identity, record_ids=(), *, all_records=False, confirmed=False):
        """FIX-RELEASE-03: commit relational deletion before safe orphan-file cleanup."""
        if confirmed is not True:
            raise ValueError('Silme onayı gerekiyor.')
        ids = set(record_ids)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in ids):
            raise ValueError('Geçersiz ihlal kimliği.')
        if not all_records and not ids:
            raise ValueError('Silinecek kayıt seçilmedi.')
        warnings, candidates, deleted = [], set(), 0
        with archive_operation():
            with self.auth.session_scope() as db:
                db.execute(text('BEGIN IMMEDIATE'))
                self.auth.validate_in_session(db, identity, 'settings')
                query = db.query(ViolationORM)
                records = query.all() if all_records else query.filter(ViolationORM.id.in_(ids)).all()
                if not all_records and len(records) != len(ids):
                    raise ValueError('Bazı kayıtlar değişmiş; listeyi yenileyin.')
                for record in records:
                    if record.evidence_image_path:
                        candidates.add(record.evidence_image_path)
                    db.query(SystemSettingsORM).filter_by(setting_key=REVIEW_KEY+str(record.id)).delete()
                    db.delete(record)
                deleted = len(records)
                db.flush()
                vehicles = db.query(VehicleORM).filter(~VehicleORM.violations.any()).all()
                for vehicle in vehicles:
                    db.delete(vehicle)
                db.flush()
                videos = db.query(VideoORM).filter(~VideoORM.id.in_(
                    db.query(VehicleORM.video_id).filter(VehicleORM.video_id.isnot(None)))).all()
                for video in videos:
                    db.query(SystemSettingsORM).filter_by(setting_key=VIDEO_KEY+str(video.id)).delete()
                    db.delete(video)
                if all_records:
                    db.query(SystemSettingsORM).filter(
                        SystemSettingsORM.setting_key.startswith(REVIEW_KEY) |
                        SystemSettingsORM.setting_key.startswith(VIDEO_KEY)).delete(synchronize_session=False)
                remaining = [r[0] for r in db.query(ViolationORM.evidence_image_path).all() if r[0]]
                # Resolve aliases too: two different relative paths can reference one image.
                shared = set()
                if self.evidence_store is not None:
                    for value in remaining:
                        try:
                            shared.add(self.evidence_store.resolve(value))
                        except (ValueError, OSError):
                            pass
                db.commit()
            cleaned = 0
            for value in candidates:
                try:
                    if self.evidence_store is None:
                        raise ValueError('Kanıt kökü tanımlı değil; dosya korundu.')
                    path = self.evidence_store.resolve(value)
                    if path in shared or value in remaining:
                        continue
                    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'} or not path.is_relative_to(self.evidence_store.root):
                        raise ValueError('Yalnız kanıt alanındaki görüntüler temizlenebilir.')
                    if path.is_file():
                        path.unlink()
                        cleaned += 1
                except (OSError, ValueError) as error:
                    warnings.append(str(error))
            return dict(deleted=deleted, vehicles=len(vehicles), videos=len(videos),
                        cleaned_files=cleaned, warnings=warnings)

    def query(self, identity, plate="", start=None, end=None, *, limit=500, permission="violations") -> tuple[ArchivedViolation, ...]:
        # Reports reuse detached archive rows with an explicit unlimited query.
        self.auth.validate_session(identity, permission)
        if start is not None and end is not None and start > end:
            raise ValueError("Başlangıç tarihi bitiş tarihinden sonra olamaz.")
        with self.auth.session_scope() as session:
            self.auth.validate_in_session(session, identity, permission)
            records = SqlAlchemyViolationRepository(session).search_violations(plate.strip(), start, end, limit=limit)
            videos, rows = {}, []
            for record in records:
                vehicle = record.vehicle
                video_id = vehicle.video_id
                if video_id not in videos:
                    video = VideoRepository(session).get_by_id(video_id) if video_id is not None else None
                    videos[video_id] = video.filename if video is not None else "Video bilgisi yok"
                rows.append(ArchivedViolation(
                    record.id, record.timestamp, video_id, videos[video_id], vehicle.vehicle_type,
                    vehicle.track_id, vehicle.plate_number, record.speed, record.speed_limit,
                    record.fine_amount, record.penalty_points, record.evidence_image_path,
                    *review_status(session, record),
                ))
        # Re-check outside the read snapshot before presenting protected results.
        self.auth.validate_session(identity, permission)
        return tuple(rows)
