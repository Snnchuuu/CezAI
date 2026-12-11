"""Explicit, authorized enrichment of one committed violation; no implicit DB."""

from sqlalchemy import exists, select, update
from src.database.models import VehicleORM, ViolationORM
from cezai.vision.plate_reader import normalize_plate


class LatePlateLinker:
    """Inject session_factory and the application's authorization check explicitly.

    The pipeline supplies a snapshot from this run, after its observer committed.
    Shared vehicle rows are rejected: their plate would relabel other violations.
    """

    def __init__(self, *, session_factory, authorize, after_link=None):
        self.session_factory, self.authorize = session_factory, authorize
        self.after_link = after_link

    def __call__(self, original, plate: str) -> bool:
        if (not isinstance(plate, str) or normalize_plate(plate) != plate
                or original.license_plate is not None
                or not isinstance(original.database_record_id, int)
                or isinstance(original.database_record_id, bool)
                or original.database_record_id <= 0
                or not isinstance(original.video_id, int) or isinstance(original.video_id, bool)
                or original.video_id <= 0):
            return False
        db = self.session_factory()
        primary_error = None
        try:
            self.authorize(db)
            # FIX-PLATE-07: compare-and-set only the empty plate on the exact
            # committed event. No track-only lookup, insert or event re-notify.
            target = select(ViolationORM.vehicle_id).where(
                ViolationORM.id == original.database_record_id,
                ViolationORM.timestamp == original.timestamp,
                ViolationORM.speed == original.speed,
                ViolationORM.speed_limit == original.speed_limit,
                ViolationORM.fine_amount == original.fine_amount,
                ViolationORM.penalty_points == original.penalty_points,
                ViolationORM.evidence_image_path == original.evidence_frame_path,
            )
            another_event = exists().where(
                ViolationORM.vehicle_id == VehicleORM.id,
                ViolationORM.id != original.database_record_id)
            result = db.execute(update(VehicleORM).where(
                VehicleORM.id.in_(target), VehicleORM.video_id == original.video_id,
                VehicleORM.track_id == original.track_id,
                VehicleORM.vehicle_type == original.vehicle_type,
                VehicleORM.plate_number.is_(None), ~another_event,
            ).values(plate_number=plate).execution_options(synchronize_session=False))
            if result.rowcount != 1:
                db.rollback()
                return False
            if self.after_link is not None:
                self.after_link(db)
            db.commit()
            return True
        except BaseException as error:
            primary_error = error
            try:
                db.rollback()
            except BaseException as cleanup:
                error.add_note(f"Late plate rollback also failed: {cleanup!r}")
            raise
        finally:
            try:
                db.close()
            except BaseException as cleanup:
                if primary_error is None:
                    raise
                primary_error.add_note(f"Late plate close also failed: {cleanup!r}")
