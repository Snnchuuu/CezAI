from dataclasses import replace
from datetime import datetime
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from cezai.core.late_plate import LatePlateLinker
from cezai.core.observers import DatabaseLoggingObserver, ViolationEvent, ViolationSubject
from src.database.connection import Base
from src.database.models import VehicleORM, VideoORM, ViolationORM
from src.database.repository import SqlAlchemyViolationRepository


@pytest.fixture
def isolated(tmp_path):
    engine = create_engine('sqlite:///' + str(tmp_path / 'late.db'))
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions() as db:
        db.add_all([VideoORM(id=7, filename='rear.mp4'), VideoORM(id=8, filename='other.mp4')])
        db.commit()
    yield sessions
    engine.dispose()


def event():
    return ViolationEvent(14, 'car', 130, 100, 3135, 15, video_id=7,
                          evidence_frame_path='original.jpg', timestamp=datetime(2026, 12, 10, 12))


def persist(sessions, original):
    DatabaseLoggingObserver(session_factory=sessions).on_violation(original)


def test_enrichment_changes_only_empty_plate_and_keeps_queries(isolated):
    original = event()
    persist(isolated, original)
    authorize = Mock()
    link = LatePlateLinker(session_factory=isolated, authorize=authorize)
    assert link(original, '51 DP 343')
    assert not link(original, '51 BP 402')  # cannot overwrite, even with same original event
    with isolated() as db:
        row = db.query(ViolationORM).one()
        assert (row.speed, row.speed_limit, row.fine_amount, row.penalty_points,
                row.timestamp, row.evidence_image_path) == (130, 100, 3135, 15, original.timestamp, 'original.jpg')
        assert db.query(VehicleORM).count() == db.query(ViolationORM).count() == 1
        repo = SqlAlchemyViolationRepository(db)
        assert len(repo.get_by_plate('51 DP 343')) == len(repo.search_violations('51 DP 343')) == 1
    assert authorize.call_count == 2


@pytest.mark.parametrize('change', [dict(video_id=8), dict(track_id=61), dict(vehicle_type='truck'),
    dict(database_record_id=999), dict(timestamp=datetime(2025, 1, 1)), dict(speed=140),
    dict(speed_limit=120), dict(fine_amount=999), dict(penalty_points=20),
    dict(evidence_frame_path='different.jpg'), dict(license_plate='51 DP 343')])
def test_other_event_identity_or_modified_fields_cannot_link(isolated, change):
    original = event()
    persist(isolated, original)
    assert not LatePlateLinker(session_factory=isolated, authorize=lambda db: None)(replace(original, **change), '51 DP 343')
    with isolated() as db:
        assert db.query(VehicleORM).one().plate_number is None


def test_shared_vehicle_row_and_foreign_normalization_are_rejected(isolated):
    original = event()
    persist(isolated, original)
    link = LatePlateLinker(session_factory=isolated, authorize=lambda db: None)
    assert not link(original, 'L SH 4775')
    persist(isolated, event())
    assert not link(original, '51 DP 343')


def test_authorization_failure_cannot_write(isolated):
    original = event()
    persist(isolated, original)
    link = LatePlateLinker(session_factory=isolated, authorize=Mock(side_effect=PermissionError('revoked')))
    with pytest.raises(PermissionError):
        link(original, '51 DP 343')
    with isolated() as db:
        assert db.query(VehicleORM).one().plate_number is None


def test_commit_failure_rolls_back_the_plate_update(isolated):
    original = event()
    persist(isolated, original)
    db = isolated()
    db.commit = Mock(side_effect=OSError('commit failed'))
    link = LatePlateLinker(session_factory=lambda: db, authorize=lambda db: None)
    with pytest.raises(OSError, match='commit failed'):
        link(original, '51 DP 343')
    with isolated() as fresh:
        assert fresh.query(VehicleORM).one().plate_number is None
        assert fresh.query(ViolationORM).count() == 1


def test_same_track_id_in_other_video_cannot_be_relabelled(isolated):
    first, other = event(), replace(event(), video_id=8)
    persist(isolated, first)
    persist(isolated, other)
    link = LatePlateLinker(session_factory=isolated, authorize=lambda db: None)
    assert not link(replace(first, database_record_id=other.database_record_id), '51 DP 343')
    assert link(first, '51 DP 343')
    with isolated() as db:
        assert db.query(VehicleORM).filter_by(video_id=7).one().plate_number == '51 DP 343'
        assert db.query(VehicleORM).filter_by(video_id=8).one().plate_number is None


def test_pipeline_links_once_without_notifying_again(isolated):
    from test_pipeline import session, track
    subject, alert = ViolationSubject(), Mock()
    subject.attach(DatabaseLoggingObserver(session_factory=isolated))
    subject.attach(alert)
    link = Mock(wraps=LatePlateLinker(session_factory=isolated, authorize=lambda db: None))
    pipeline, *_ = session([[track(14)]] * 4, plates={(14, 2): '51 DP 343', (14, 3): '51 DP 343'},
                           subject=subject, require_confirmed_plate=True, late_plate_linker=link)
    results = list(pipeline.run())
    assert sum(len(r.violations) for r in results) == 1
    assert alert.on_violation.call_count == link.call_count == 1
    with isolated() as db:
        assert db.query(VehicleORM).one().plate_number == '51 DP 343'


@pytest.mark.parametrize('reset', ['teleport', 'expiry', 'unconfirmed', 'class_change', 'gap_class_change'])
def test_pipeline_cannot_bind_after_identity_reset_or_unconfirmed(isolated, reset):
    from test_pipeline import session, track
    subject = ViolationSubject()
    subject.attach(DatabaseLoggingObserver(session_factory=isolated))
    link = Mock(return_value=True)
    tracks = [[track(14)], [track(14)]]
    if reset == 'teleport':
        tracks[1] = [track(14, x=80)]
    elif reset == 'class_change':
        tracks[1] = [track(14, name='truck')]
    elif reset == 'gap_class_change':
        tracks = [[track(14)], [], [track(14, name='truck')]]
    elif reset == 'expiry':
        tracks = [[track(14)]] + [[]] * 7 + [[track(14)]]
    index = len(tracks) - 1
    pipeline, _, _, plates, _ = session(tracks, plates={(14, index): '51 DP 343'},
        subject=subject, require_confirmed_plate=True, late_plate_linker=link)
    plates.is_confirmed.return_value = reset != 'unconfirmed'
    list(pipeline.run())
    link.assert_not_called()
