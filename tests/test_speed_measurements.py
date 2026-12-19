import pytest

from cezai.vision.homography import ViewTransformer
from cezai.vision.speed_estimator import SpeedEstimator


def estimator():
    view = ViewTransformer([(0, 0), (100, 0), (100, 100), (0, 100)], 100, 100)
    return SpeedEstimator(view, 10, window_size=2, min_frames=2)


def test_current_constant_speed_and_stale_fallback_are_distinct():
    speed = estimator()
    first = speed.update_measurement(1, (10, 10), 0)
    assert first.display_speed is None
    assert first.reason == "insufficient_data"
    assert not first.penalty_eligible
    measured = speed.update_measurement(1, (11, 10), 1)
    same = speed.update_measurement(1, (12, 10), 2)
    stale = speed.update_measurement(1, (99, 10), 3)
    assert measured.display_speed == same.display_speed == stale.display_speed == 36
    assert measured.penalty_eligible and same.penalty_eligible
    assert not stale.is_current and not stale.is_valid and not stale.penalty_eligible
    assert stale.reason == "unrealistic_speed"


def test_outside_invalid_time_and_clear_reset_status():
    speed = estimator()
    speed.update_measurement(1, (10, 10), 0)
    speed.update_measurement(1, (11, 10), 1)
    outside = speed.update_measurement(1, (101, 10), 2)
    assert outside.display_speed == 36
    assert not outside.penalty_eligible
    assert outside.reason == "outside_measurement_area"
    invalid_time = speed.update_measurement(1, (12, 10), 1)
    assert invalid_time.reason == "invalid_elapsed_time"
    assert not invalid_time.penalty_eligible
    speed.clear_track(1)
    assert speed.update_measurement(1, (10, 10), 3).display_speed is None
    speed.reset()
    assert speed.get_speed(1) is None
    assert speed.update_measurement(1, (10, 10), 4).reason == "insufficient_data"


def test_legacy_update_return_values_match_new_api_over_identical_inputs():
    legacy, rich = estimator(), estimator()
    for index, point in enumerate([(10, 10), (11, 10), (12, 10), (99, 10), (101, 10)]):
        value = legacy.update(1, point, index)
        measurement = rich.update_measurement(1, point, index)
        if measurement.reason == "outside_measurement_area":
            assert value is None  # old update contract remains unchanged
        else:
            assert value == measurement.display_speed
        assert legacy.get_speed(1) == rich.get_speed(1)
