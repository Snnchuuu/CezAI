from contextlib import closing
from datetime import datetime
from unittest.mock import Mock

import numpy as np
import pytest

from cezai.core.observers import ViolationSubject
from cezai.core.pipeline import LegacySpeedAdapter, SpeedMeasurement, VideoPipeline
from cezai.vision.homography import ViewTransformer
from cezai.vision.speed_estimator import SpeedEstimator
from cezai.vision.tracker import TrackedVehicle


def track(track_id=1, name="car", x=10, y=10):
    return TrackedVehicle(track_id, (x - 1, y - 2, x + 1, y), .9, 2, name)


def valid(speed):
    return SpeedMeasurement(speed, True, True, "measured")


class Reader:
    fps = 10.0

    def __init__(self, count):
        self.frames = [np.full((20, 20, 3), i, np.uint8) for i in range(count)]
        self.read_count = 0
        self.released = 0
        self.cleanup_error = None

    def read_frames(self):
        for index, frame in enumerate(self.frames):
            self.read_count += 1
            yield index, frame

    def release(self):
        self.released += 1
        if self.cleanup_error:
            raise self.cleanup_error


class Measurements:
    def __init__(self, values):
        self.values = values
        self.calls = []
        self.cleared = []

    def update(self, track_id, point, frame_idx):
        self.calls.append((track_id, frame_idx))
        return self.values.get((track_id, frame_idx), valid(130))

    def clear_track(self, track_id):
        self.cleared.append(track_id)


def session(tracks, values=None, plates=None, **kwargs):
    reader = Reader(len(tracks))
    tracker = Mock()
    tracker.track.side_effect = tracks
    plate_reader = Mock()
    plate_reader.update.side_effect = lambda tid, frame, box, idx: (plates or {}).get((tid, idx))
    measurements = Measurements(values or {})
    view = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 100, 100)
    defaults = dict(
        video_id=7, view_transformer=view,
        speed_limits={"car": 100, "truck": 90, "bus": 100, "motorcycle": 100},
        reader_factory=lambda path: reader, tracker_factory=lambda: tracker,
        plate_reader_factory=lambda: plate_reader,
        measurement_factory=lambda transformer, fps: measurements,
    )
    defaults.update(kwargs)
    return VideoPipeline("synthetic.mp4", **defaults), reader, tracker, plate_reader, measurements


def test_no_penalty_without_measurement_or_for_unverified_stale_speed():
    pipeline, reader, _, _, _ = session(
        [[track()], [track()], [track()]],
        {(1, 0): SpeedMeasurement(None, False, False, "insufficient"),
         (1, 1): SpeedMeasurement(150, False, False, "stale"),
         (1, 2): valid(150)},
    )
    results = list(pipeline.run())
    assert [len(r.violations) for r in results] == [0, 0, 1]
    assert results[1].vehicles[0].measurement.display_speed == 150
    assert not results[1].vehicles[0].measurement.penalty_eligible
    assert reader.released == 1


def test_outside_area_does_not_call_measurement_or_generate_penalty():
    pipeline, _, _, _, measurements = session([[track()], [track(y=101)]],
        {(1, 0): SpeedMeasurement(150, False, False, "unverified")})
    results = list(pipeline.run())
    outside = results[1].vehicles[0].measurement
    assert outside.display_speed == 150
    assert outside.reason == "outside_measurement_area"
    assert not outside.penalty_eligible
    assert not results[1].violations
    assert measurements.calls == [(1, 0)]
    assert measurements.cleared == [1]


@pytest.mark.parametrize("speed,fine,points", [(110, 1506, 10), (130, 3135, 15), (150, 6439, 20)])
def test_penalty_details_event_fields_evidence_and_timing(speed, fine, points):
    when = datetime(2026, 12, 10, 12, 0)
    writer = Mock(return_value="evidence/frame.jpg")
    observer = Mock()
    subject = ViolationSubject()
    subject.attach(observer)
    pipeline, reader, _, _, _ = session([[track()]], {(1, 0): valid(speed)},
        plates={(1, 0): "06 ABC 123"}, clock=lambda: when,
        subject=subject, evidence_writer=writer)
    result = list(pipeline.run())[0]
    event = result.violations[0]
    assert (event.fine_amount, event.penalty_points) == (fine, points)
    assert (event.video_id, event.track_id, event.vehicle_type) == (7, 1, "car")
    assert event.license_plate == "06 ABC 123"
    assert event.timestamp == when
    assert event.evidence_frame_path == "evidence/frame.jpg"
    assert not np.array_equal(event.evidence_frame, reader.frames[0])
    assert not reader.frames[0].any()  # Marking must leave the original frame intact.
    assert not np.shares_memory(event.evidence_frame, reader.frames[0])
    writer.assert_called_once_with(event, 0, 0.0)
    observer.on_violation.assert_called_once_with(event)


def test_only_once_even_after_track_disappears_and_reappears():
    subject, observer = ViolationSubject(), Mock()
    subject.attach(observer)
    pipeline, _, _, plates, measurements = session(
        [[track()], [track()], [], [track()]], subject=subject)
    results = list(pipeline.run())
    assert sum(len(r.violations) for r in results) == 1
    observer.on_violation.assert_called_once()
    assert measurements.cleared == [1]
    plates.clear_track.assert_not_called()  # Plate continuity is independent of the speed reset.


def test_unknown_plate_stays_none_and_late_plate_does_not_resend_event():
    pipeline, _, _, _, _ = session([[track()], [track()]], plates={(1, 1): "06 ABC 123"})
    results = list(pipeline.run())
    assert results[0].violations[0].license_plate is None
    assert results[0].violations[0].evidence_frame_path is None
    assert results[1].vehicles[0].license_plate == "06 ABC 123"
    assert not results[1].violations
    assert results[0].vehicles[0].license_plate is None  # immutable frame snapshot


def test_multiple_tracks_match_type_speed_plate_and_limit():
    pipeline, _, _, _, _ = session([[track(1), track(2, "truck")]],
        {(1, 0): valid(105), (2, 0): valid(117)},
        plates={(1, 0): "06 ABC 123", (2, 0): "34 AB 123"})
    result = list(pipeline.run())[0]
    assert len(result.violations) == 1
    event = result.violations[0]
    assert (event.track_id, event.vehicle_type, event.speed_limit) == (2, "truck", 90)
    assert event.license_plate == "34 AB 123"
    assert event.fine_amount == 3135


def test_different_video_sessions_do_not_share_objects_or_dedup_state():
    first = session([[track()]], video_id=7)
    second = session([[track()]], video_id=8)
    a, b = list(first[0].run())[0], list(second[0].run())[0]
    assert a.violations[0].video_id == 7
    assert b.violations[0].video_id == 8
    assert a.violations[0].track_id == b.violations[0].track_id == 1
    for index in (1, 2, 3, 4):
        assert first[index] is not second[index]
    first[2].reset.assert_not_called()
    second[2].reset.assert_not_called()


def test_observer_failure_stops_session_no_retry_and_preserves_primary_error():
    subject = ViolationSubject()
    first, broken, last = Mock(), Mock(), Mock()
    failure = RuntimeError("database write failed")
    broken.on_violation.side_effect = failure
    for observer in (first, broken, last):
        subject.attach(observer)
    pipeline, reader, _, _, _ = session([[track()], [track()]], subject=subject)
    reader.cleanup_error = OSError("release failed")
    with pytest.raises(RuntimeError) as caught:
        list(pipeline.run())
    assert caught.value is failure
    assert "release failed" in failure.__notes__[0]
    assert reader.read_count == 1
    assert reader.released == 1
    first.on_violation.assert_called_once()
    broken.on_violation.assert_called_once()
    last.on_violation.assert_not_called()
    with pytest.raises(RuntimeError, match="only run once"):
        list(pipeline.run())
    assert broken.on_violation.call_count == 1


@pytest.mark.parametrize("phase", ["tracker_init", "plates_init", "measurements_init", "tracking", "ocr", "writer"])
def test_processing_failures_always_release_reader(phase):
    failure = RuntimeError(phase)
    def fail(*args):
        raise failure
    pipeline, reader, tracker, plates, _ = session([[track()]])
    if phase.endswith("init"):
        setattr(pipeline, {"tracker_init": "tracker_factory", "plates_init": "plate_reader_factory",
                           "measurements_init": "measurement_factory"}[phase], fail)
    elif phase == "tracking":
        tracker.track.side_effect = failure
    elif phase == "ocr":
        plates.update.side_effect = failure
    else:
        pipeline.evidence_writer = fail
    with pytest.raises(RuntimeError) as caught:
        list(pipeline.run())
    assert caught.value is failure
    assert reader.released == 1


def test_cooperative_stop_and_explicit_generator_close_release_reader():
    pipeline, reader, _, _, _ = session([[track()], [track()]])
    with closing(pipeline.run()) as results:
        next(results)
    assert reader.read_count == 1
    assert reader.released == 1
    other, other_reader, _, _, _ = session([[track()]])
    assert list(other.run(should_stop=lambda: True)) == []
    assert other_reader.read_count == 0
    assert other_reader.released == 1


def test_cleanup_failure_without_primary_error_is_reported():
    pipeline, reader, _, _, _ = session([])
    reader.cleanup_error = OSError("release failed")
    with pytest.raises(OSError, match="release failed"):
        list(pipeline.run())


@pytest.mark.parametrize("speed", [float("nan"), float("inf"), -1])
def test_invalid_speed_cannot_generate_event(speed):
    pipeline, _, _, _, _ = session([[track()]], {(1, 0): valid(speed)})
    result = list(pipeline.run())[0]
    assert not result.violations
    assert result.vehicles[0].measurement.reason == "invalid_speed"


@pytest.mark.parametrize("video_id,error", [(None, TypeError), (True, TypeError), (0, ValueError), (-1, ValueError)])
def test_video_id_is_required_and_validated(video_id, error):
    with pytest.raises(error):
        session([], video_id=video_id)


def test_default_pipeline_uses_public_legacy_adapter_and_never_guesses_freshness():
    pipeline, _, _, _, _ = session([[track()], [track()]])
    estimator = Mock()
    estimator.update.return_value = 130
    estimator.get_speed.return_value = 130
    pipeline.measurement_factory = lambda view, fps: LegacySpeedAdapter(estimator)
    results = list(pipeline.run())
    assert not any(r.violations for r in results)
    assert all(r.vehicles[0].measurement.reason == "freshness_unverified" for r in results)


def test_legacy_adapter_insufficient_data_with_actual_speed_estimator():
    view = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 100, 100)
    adapter = LegacySpeedAdapter(SpeedEstimator(view, 10, min_frames=2))
    measurement = adapter.update(1, (10, 10), 0)
    assert measurement.display_speed is None
    assert measurement.reason == "insufficient_or_invalid"
    assert not measurement.penalty_eligible


def test_legacy_valid_constant_speed_is_not_misclassified_by_value_equality():
    view = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 100, 100)
    adapter = LegacySpeedAdapter(SpeedEstimator(view, 10, window_size=2, min_frames=2))
    adapter.update(1, (10, 10), 0)
    first = adapter.update(1, (11, 10), 1)
    second = adapter.update(1, (12, 10), 2)
    assert first.display_speed == second.display_speed == 36
    assert first.reason == second.reason == "freshness_unverified"
    assert not first.penalty_eligible and not second.penalty_eligible


def test_legacy_unrealistic_speed_fallback_is_never_penalizable():
    view = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 100, 100)
    adapter = LegacySpeedAdapter(SpeedEstimator(view, 10, window_size=2, min_frames=2))
    adapter.update(1, (10, 10), 0)
    accepted = adapter.update(1, (11, 10), 1)
    fallback = adapter.update(1, (99, 10), 2)
    assert accepted.display_speed == fallback.display_speed == 36
    assert not fallback.is_current and not fallback.penalty_eligible


def test_certified_equal_speeds_remain_eligible():
    # A future freshness-aware source must be accepted even if values are equal.
    pipeline, _, _, _, _ = session([[track()], [track()]],
        {(1, 0): valid(130), (1, 1): valid(130)})
    results = list(pipeline.run())
    assert all(r.vehicles[0].measurement.penalty_eligible for r in results)
    assert sum(len(r.violations) for r in results) == 1


def test_outside_then_reentry_requires_new_certified_measurement():
    pipeline, _, _, _, measurements = session(
        [[track()], [track(y=101)], [track()]],
        {(1, 0): SpeedMeasurement(150, False, False, "unverified"),
         (1, 2): SpeedMeasurement(None, False, False, "insufficient")})
    results = list(pipeline.run())
    assert not any(r.violations for r in results)
    assert measurements.cleared == [1]
    assert results[2].vehicles[0].measurement.display_speed is None


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_fps_releases_reader_before_model_creation(fps):
    pipeline, reader, tracker, _, _ = session([[track()]])
    reader.fps = fps
    with pytest.raises(ValueError, match="FPS"):
        list(pipeline.run())
    assert reader.released == 1
    tracker.track.assert_not_called()


def test_reader_iteration_failure_is_preserved_and_resource_closed():
    pipeline, reader, _, _, _ = session([])
    failure = RuntimeError("decode failed")
    def broken_frames():
        raise failure
        yield  # make this a failing generator
    reader.read_frames = broken_frames
    with pytest.raises(RuntimeError) as caught:
        list(pipeline.run())
    assert caught.value is failure
    assert reader.released == 1


def test_invalid_evidence_path_does_not_notify_observers():
    subject, observer = ViolationSubject(), Mock()
    subject.attach(observer)
    pipeline, reader, _, _, _ = session([[track()]], subject=subject,
                                       evidence_writer=lambda *args: None)
    with pytest.raises(ValueError, match="evidence_writer"):
        list(pipeline.run())
    observer.on_violation.assert_not_called()
    assert reader.released == 1


def test_duplicate_tracks_fail_before_notification():
    pipeline, reader, _, _, _ = session([[track(), track()]])
    with pytest.raises(ValueError, match="Duplicate track_id"):
        list(pipeline.run())
    assert reader.released == 1


def test_default_tracker_factory_constructs_new_detector_and_tracker(monkeypatch):
    from cezai.core import pipeline as module
    detectors, trackers = [], []
    def detector_factory():
        item = Mock()
        detectors.append(item)
        return item
    def tracker_factory(*, detector):
        item = Mock(detector=detector)
        trackers.append(item)
        return item
    monkeypatch.setattr(module, "VehicleDetector", detector_factory)
    monkeypatch.setattr(module, "VehicleTracker", tracker_factory)
    first, second = module._new_tracker(), module._new_tracker()
    assert first is not second
    assert detectors[0] is not detectors[1]
    assert first.detector is detectors[0]
    assert second.detector is detectors[1]


def test_native_measurement_api_enables_only_current_valid_penalties():
    from cezai.core.pipeline import _new_measurements
    pipeline, _, _, _, _ = session(
        [[track(x=x)] for x in (10, 14, 18, 22, 26)],
        measurement_factory=_new_measurements)
    results = list(pipeline.run())
    assert all(not result.violations for result in results[:4])
    last = results[-1]
    assert last.vehicles[0].measurement.penalty_eligible
    assert last.violations[0].speed == pytest.approx(144)
    assert last.violations[0].fine_amount == 3135


def test_native_unrealistic_fallback_cannot_create_new_penalty():
    from cezai.core.pipeline import _new_measurements
    pipeline, _, _, _, _ = session(
        [[track(x=x)] for x in (10, 14, 18, 22, 26, 99)],
        measurement_factory=_new_measurements, speed_limits={"car": 200})
    with closing(pipeline.run()) as frames:
        first = [next(frames) for _ in range(5)]
        assert first[-1].vehicles[0].measurement.penalty_eligible
        assert not first[-1].violations
        pipeline.speed_limits["car"] = 100
        stale = next(frames)
    assert stale.vehicles[0].measurement.display_speed == pytest.approx(144)
    assert stale.vehicles[0].measurement.reason == "unrealistic_speed"
    assert not stale.vehicles[0].measurement.penalty_eligible
    assert not stale.violations


def test_consumer_close_surfaces_reader_cleanup_failure():
    pipeline, reader, _, _, _ = session([[track()], [track()]])
    frames = pipeline.run()
    next(frames)
    reader.cleanup_error = OSError("close failed")
    with pytest.raises(OSError, match="close failed"):
        frames.close()
    assert reader.released == 1
