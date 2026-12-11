"""Pilot candidates are not vehicle plates. Approval and linking are atomic."""
from datetime import datetime
import json

from sqlalchemy import text
from cezai.core.late_plate import LatePlateLinker
from cezai.core.observers import ViolationEvent
from src.database.repository import SettingsRepository

VIDEO_KEY = 'ocr.pilot.video.'
REVIEW_KEY = 'ocr.review.record.'


def review_status(session, record):
    settings = SettingsRepository(session)
    if settings.get_setting(VIDEO_KEY + str(record.vehicle.video_id)) != 'manual':
        return 'legacy', None
    value = settings.get_setting(REVIEW_KEY + str(record.id))
    data = json.loads(value) if value else {}
    if data.get('state') == 'verified' and record.vehicle.plate_number == data.get('candidate'):
        return 'manual_verified', data.get('candidate')
    return 'manual_pending', data.get('candidate')


def require_reviewed(session, records):
    for record in records:
        if review_status(session, record)[0] == 'manual_pending':
            raise ValueError('Pilot kaydı manuel plaka doğrulaması bekliyor; ceza çıktısı oluşturulamaz.')


class PlateReviewService:
    def __init__(self, auth):
        self.auth = auth

    def _authorize(self, db, identity):
        db.execute(text('BEGIN IMMEDIATE'))
        self.auth.validate_in_session(db, identity, 'violations')

    def propose(self, identity, original, candidate):
        # FIX-PLATE-09: two OCR votes create a review candidate, not an approved plate.
        if original.database_record_id is None:
            return False
        fields = ('track_id', 'vehicle_type', 'speed', 'speed_limit', 'fine_amount',
                  'penalty_points', 'video_id', 'license_plate', 'evidence_frame_path',
                  'timestamp', 'database_record_id')
        snapshot = {name: getattr(original, name) for name in fields}
        snapshot['timestamp'] = snapshot['timestamp'].isoformat()
        with self.auth.session_scope() as db:
            self._authorize(db, identity)
            settings = SettingsRepository(db)
            if settings.get_setting(VIDEO_KEY + str(original.video_id)) != 'manual':
                return False
            key = REVIEW_KEY + str(original.database_record_id)
            if settings.get_setting(key) is not None:
                return False
            settings.set_setting(key, json.dumps(dict(state='pending', candidate=candidate,
                original=snapshot), allow_nan=False), commit=False)
            db.commit()
        return True

    def approve(self, identity, record_id, candidate, *, evidence_checked=False):
        from cezai.ui.workers import VideoSession
        if VideoSession.has_active_session():
            raise ValueError('Manuel doğrulamadan önce analizi durdurun.')
        if evidence_checked is not True:
            raise ValueError('Plaka kanıt görüntüsünden bağımsız olarak okunmalıdır.')
        self.auth.validate_session(identity, 'violations')
        key = REVIEW_KEY + str(record_id)
        with self.auth.session_scope() as db:
            self.auth.validate_in_session(db, identity, 'violations')
            value = SettingsRepository(db).get_setting(key)
        if value is None:
            raise ValueError('Doğrulanacak OCR adayı yok.')
        data = json.loads(value)
        if data['state'] != 'pending' or candidate != data['candidate']:
            raise ValueError('OCR adayı değişmiş veya zaten incelenmiş.')
        original = dict(data['original'])
        original['timestamp'] = datetime.fromisoformat(original['timestamp'])
        original = ViolationEvent(**original)
        def authorize(db):
            self._authorize(db, identity)
            if SettingsRepository(db).get_setting(key) != value:
                raise ValueError('İnceleme kaydı eşzamanlı değişti.')
        def after_link(db):
            data.update(state='verified', reviewed_by=identity.user_id,
                        reviewed_at=datetime.now().isoformat())
            SettingsRepository(db).set_setting(key, json.dumps(data), commit=False)
        # FIX-PLATE-09: row update and review audit commit together; no new penalty.
        return LatePlateLinker(session_factory=self.auth.create_session,
            authorize=authorize, after_link=after_link)(original, candidate)
