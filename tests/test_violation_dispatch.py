"""Existing Observer contracts, with no real database connection."""

from unittest.mock import Mock

import pytest

from cezai.core import observers
from cezai.core.observers import (
    ConsoleAlertObserver, DatabaseLoggingObserver, ViolationEvent, ViolationSubject,
)


def event():
    return ViolationEvent(1, "car", 130, 100, 3135, penalty_points=15, video_id=7)


def test_subject_attach_detach_and_notification_order():
    subject = ViolationSubject()
    calls = []
    first = Mock(on_violation=lambda value: calls.append(("first", value)))
    second = Mock(on_violation=lambda value: calls.append(("second", value)))
    subject.attach(first)
    subject.attach(first)
    subject.attach(second)
    value = event()
    subject.notify(value)
    assert calls == [("first", value), ("second", value)]
    subject.detach(first)
    subject.detach(first)
    calls.clear()
    subject.notify(value)
    assert calls == [("second", value)]


def test_existing_subject_stops_at_first_observer_error():
    subject = ViolationSubject()
    first, broken, last = Mock(), Mock(), Mock()
    failure = RuntimeError("database unavailable")
    broken.on_violation.side_effect = failure
    for observer in (first, broken, last):
        subject.attach(observer)
    value = event()
    with pytest.raises(RuntimeError) as caught:
        subject.notify(value)
    assert caught.value is failure
    first.on_violation.assert_called_once_with(value)
    last.on_violation.assert_not_called()


def test_database_observer_maps_fields_and_closes_session(monkeypatch):
    session, repository = Mock(), Mock()
    monkeypatch.setattr(observers, "SessionLocal", Mock(return_value=session))
    factory = Mock(return_value=repository)
    monkeypatch.setattr(observers, "SqlAlchemyViolationRepository", factory)
    value = event()
    value.evidence_frame_path = "evidence/frame.jpg"
    DatabaseLoggingObserver().on_violation(value)
    factory.assert_called_once_with(session)
    repository.add_violation.assert_called_once_with(
        track_id=1, vehicle_type="car", plate_number=None, speed=130,
        speed_limit=100, fine_amount=3135, penalty_points=15,
        evidence_image_path="evidence/frame.jpg", video_id=7,
        timestamp=value.timestamp,
    )
    session.close.assert_called_once()
    session.rollback.assert_not_called()


def test_database_observer_rolls_back_closes_and_propagates_failure(monkeypatch):
    session, repository = Mock(), Mock()
    failure = RuntimeError("write failed")
    repository.add_violation.side_effect = failure
    monkeypatch.setattr(observers, "SessionLocal", lambda: session)
    monkeypatch.setattr(observers, "SqlAlchemyViolationRepository", lambda db: repository)
    with pytest.raises(RuntimeError) as caught:
        DatabaseLoggingObserver().on_violation(event())
    assert caught.value is failure
    session.rollback.assert_called_once()
    session.close.assert_called_once()


def test_console_observer_receives_existing_event(capsys):
    ConsoleAlertObserver().on_violation(event())
    output = capsys.readouterr().out
    assert "Track ID: 1" in output
    assert "Penalty Points: 15" in output
