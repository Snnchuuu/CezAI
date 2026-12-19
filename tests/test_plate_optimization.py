"""Regression scenarios for bounded OCR and plate-only track continuity."""

from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from cezai.core.plate_history import PlateHistory
from cezai.vision.plate_reader import PlateReader, PlateResult, UNREADABLE
from cezai.vision.plate_schedule import PlateReadSchedule


class ScheduledReader(PlateReader):
    def __init__(self, result=None):
        self.smart_scheduling = True
        self.read_every_n_frames, self.max_reads_per_track, self.min_votes = 5, 8, 2
        self._votes, self._attempts, self._last_frame, self._schedules = {}, {}, {}, {}
        self.plate_box = (0, 0, 35, 8)
        self.detect_plate = Mock(side_effect=lambda crop: self.plate_box)
        self.read_text = Mock(return_value=result or PlateResult(UNREADABLE, False, .1))


FRAME = np.zeros((300, 400, 3), dtype=np.uint8)


def test_distant_waiting_vehicle_retains_ocr_budget_until_it_approaches():
    reader = ScheduledReader(PlateResult("06 ABC 123", True, .8))
    for index in range(0, 451):
        reader.update(1, FRAME, (0, 0, 100, 100), index)
    assert reader.read_text.call_count == 0
    assert reader._attempts.get(1, 0) == 0
    reader.plate_box = (0, 0, 70, 18)
    reader.update(1, FRAME, (0, 0, 200, 180), 465)
    reader.update(1, FRAME, (0, 0, 200, 180), 555)
    assert reader.is_confirmed(1)
    assert reader.read_text.call_count == 2
    reader.update(1, FRAME, (0, 0, 300, 250), 650)
    assert reader.read_text.call_count == 2


def test_missing_plate_does_not_spend_ocr_attempts_and_probes_are_bounded():
    reader = ScheduledReader()
    reader.plate_box = None
    for index in range(10000):
        reader.update(1, FRAME, (0, 0, 100, 100), index)
    assert reader.detect_plate.call_count <= 32
    assert not reader._attempts
    reader.read_text.assert_not_called()


def test_similar_images_stop_but_larger_plate_reopens_limited_reads():
    reader = ScheduledReader()
    reader.plate_box = (0, 0, 60, 15)
    for index in range(600):
        reader.update(1, FRAME, (0, 0, 100, 100), index)
    assert reader.read_text.call_count == 2
    reader.plate_box = (0, 0, 80, 20)
    reader.update(1, FRAME, (0, 0, 200, 200), 600)
    assert reader.read_text.call_count == 3


def test_recovery_after_ocr_budget_is_bounded_and_requires_large_improvement():
    schedule = PlateReadSchedule(reads=8, quality_area=1000, last_read=0)
    assert not schedule.ocr_due(10, 60, 20, 5, 8)
    assert schedule.ocr_due(10, 80, 20, 5, 8)
    assert not schedule.ocr_due(20, 80, 20, 5, 8)
    assert schedule.ocr_due(30, 120, 25, 5, 8)
    assert not schedule.ocr_due(40, 200, 50, 5, 8)


def test_same_frame_and_other_tracks_never_supply_duplicate_votes():
    reader = ScheduledReader(PlateResult("06 ABC 123", True, .8))
    reader.plate_box = (0, 0, 70, 18)
    reader.update(1, FRAME, (0, 0, 200, 200), 0)
    reader.update(1, FRAME, (0, 0, 200, 200), 0)
    reader.update(2, FRAME, (0, 0, 200, 200), 0)
    assert reader._votes[1] == Counter({"06 ABC 123": 1})
    assert not reader.is_confirmed(1)
    assert not reader.is_confirmed(2)
    reader.clear_track(1)
    assert 1 not in reader._schedules and 1 not in reader._votes
    assert 2 in reader._schedules
    reader.reset()
    assert not reader._schedules and not reader._votes and not reader._attempts


def test_conflicting_valid_readings_do_not_confirm_a_plate():
    reader = ScheduledReader()
    reader.plate_box = (0, 0, 70, 18)
    reader.read_text.side_effect = [PlateResult("06 ABC 123", True, .8), PlateResult("06 ABD 123", True, .8)]
    reader.update(1, FRAME, (0, 0, 200, 200), 0)
    reader.update(1, FRAME, (0, 0, 200, 200), 90)
    assert not reader.is_confirmed(1)


def test_history_preserves_short_gap_but_rejects_expired_and_teleported_identity():
    history = PlateHistory(15)
    box = (0, 0, 100, 100)
    assert not history.observe(1, box, 0)
    assert history.expire(1) == []
    assert not history.observe(1, (5, 5, 105, 105), 2)
    assert history.observe(1, (600, 0, 700, 100), 3)
    assert history.expire(19) == [1]
    assert not history.seen


def test_history_does_not_merge_distinct_ids_and_zero_grace_still_tracks_continuous_ids():
    history = PlateHistory(0)
    box = (0, 0, 100, 100)
    assert not history.observe(1, box, 0)
    assert not history.observe(2, box, 0)
    assert history.expire(1, {1}) == [2]
    assert not history.observe(1, box, 1)
    assert history.expire(2) == [1]


@pytest.mark.parametrize("box", [(0, 0, 0, 0), (float("nan"), 0, 100, 100)])
def test_invalid_spatial_evidence_cannot_reuse_votes(box):
    history = PlateHistory(15)
    history.observe(1, (0, 0, 100, 100), 0)
    assert history.observe(1, box, 1)


def test_pipeline_gap_and_class_change_preserve_votes_but_reset_speed():
    from test_pipeline import session, track, SpeedMeasurement
    reader = ScheduledReader(PlateResult("06 ABC 123", True, .8))
    reader.smart_scheduling = False
    reader.read_every_n_frames = 1
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    pipeline, _, _, _, measurements = session(
        [[track()], [], [track(name="truck")]],
        {(1, 0): SpeedMeasurement(None, False, False, "insufficient"),
         (1, 2): SpeedMeasurement(None, False, False, "insufficient")},
        plate_reader_factory=lambda: reader, require_confirmed_plate=True)
    results = list(pipeline.run())
    assert results[0].vehicles[0].license_plate is None
    assert results[2].vehicles[0].license_plate == "06 ABC 123"
    assert measurements.cleared == [1]
    assert not any(r.violations for r in results)
    assert not reader._votes  # Session completion releases plate state.


@pytest.mark.parametrize("gap,new_x", [(20, 10), (1, 18)])
def test_pipeline_expired_or_spatially_different_track_does_not_inherit_a_vote(gap, new_x):
    from test_pipeline import session, track
    reader = ScheduledReader()
    reader.smart_scheduling = False
    reader.read_every_n_frames = 1
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    pipeline, *_ = session([[track()]] + [[] for _ in range(gap)] + [[track(x=new_x)]],
        plate_reader_factory=lambda: reader, require_confirmed_plate=True)
    results = list(pipeline.run())
    assert results[-1].vehicles[0].license_plate is None


def test_reused_reader_cannot_carry_votes_between_video_sessions():
    from test_pipeline import session, track
    reader = ScheduledReader()
    reader.smart_scheduling = False
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    for video_id in (1, 2):
        pipeline, *_ = session([[track()]], video_id=video_id,
            plate_reader_factory=lambda: reader, require_confirmed_plate=True)
        assert list(pipeline.run())[0].vehicles[0].license_plate is None
    assert not reader._attempts and not reader._votes


def test_unaccepted_ocr_never_supplies_a_vote():
    reader = ScheduledReader(PlateResult(UNREADABLE, False, .99, raw_text="06"))
    reader.plate_box = (0, 0, 70, 18)
    for index in (0, 90):
        reader.update(1, FRAME, (0, 0, 200, 200), index)
    assert not reader.get_plate(1) and not reader.is_confirmed(1)


def test_legacy_zero_interval_cannot_vote_twice_from_the_same_frame():
    reader = ScheduledReader()
    reader.smart_scheduling = False
    reader.read_every_n_frames = 0
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    reader.update(1, FRAME, (0, 0, 200, 200), 5)
    reader.update(1, FRAME, (0, 0, 200, 200), 5)
    assert not reader.is_confirmed(1)


def test_continuous_class_change_keeps_plate_votes_and_resets_measurements():
    from test_pipeline import session, track
    reader = ScheduledReader()
    reader.smart_scheduling = False
    reader.read_every_n_frames = 1
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    pipeline, _, _, _, measurements = session([[track()], [track(name="truck")]],
        plate_reader_factory=lambda: reader, require_confirmed_plate=True)
    results = list(pipeline.run())
    assert results[0].vehicles[0].license_plate is None
    assert results[1].vehicles[0].license_plate == "06 ABC 123"
    assert measurements.cleared == [1]
    assert sum(len(r.violations) for r in results) == 1


def test_expired_plate_history_does_not_accumulate_departed_ids():
    history = PlateHistory(15)
    for index in range(1000):
        history.expire(index)
        history.observe(index, (0, 0, 100, 100), index)
        assert len(history.seen) <= 16
    history.expire(1016)
    assert not history.seen


@pytest.mark.parametrize("fail", [False, True])
def test_interrupted_or_failed_pipeline_clears_plate_state(fail):
    from test_pipeline import session, track
    reader = ScheduledReader()
    reader.smart_scheduling = False
    reader.read = Mock(return_value=PlateResult("06 ABC 123", True, .8))
    pipeline, _, tracker, *_ = session([[track()], [track()]], plate_reader_factory=lambda: reader)
    frames = pipeline.run()
    next(frames)
    assert reader._votes
    if fail:
        tracker.track.side_effect = RuntimeError("tracker failed")
        with pytest.raises(RuntimeError, match="tracker failed"):
            next(frames)
    else:
        frames.close()
    assert not reader._votes and not reader._attempts and not reader._schedules


def test_departing_vehicle_can_confirm_before_its_plate_shrinks_below_the_gate():
    reader = ScheduledReader(PlateResult("51 DP 343", True, .9))
    reader.departing_confirmation = True
    reader.plate_box = (0, 0, 80, 22)
    reader.update(1, FRAME, (0, 0, 200, 200), 0)
    assert not reader.is_confirmed(1)
    reader.plate_box = (0, 0, 76, 20)
    reader.update(1, FRAME, (0, 0, 190, 190), 5)
    assert reader.is_confirmed(1)
    assert reader.read_text.call_count == 2
    reader.update(1, FRAME, (0, 0, 180, 180), 10)
    assert reader.read_text.call_count == 2


def test_departing_initial_detection_retry_does_not_spend_an_ocr_attempt():
    reader = ScheduledReader()
    reader.departing_confirmation = True
    reader.plate_box = None
    reader.update(1, FRAME, (0, 0, 200, 200), 0)
    assert not reader._attempts
    reader.plate_box = (0, 0, 70, 18)
    reader.update(1, FRAME, (0, 0, 190, 190), 5)
    assert reader.read_text.call_count == 1
    assert reader._attempts[1] == 1


def test_no_early_retry_without_geometry_evidence_or_without_opt_in():
    for enabled, box in [(True, (0, 0, 200, 200)), (False, (0, 0, 190, 190))]:
        reader = ScheduledReader(PlateResult("51 DP 343", True, .9))
        reader.departing_confirmation = enabled
        reader.plate_box = (0, 0, 80, 22)
        reader.update(1, FRAME, (0, 0, 200, 200), 0)
        reader.update(1, FRAME, box, 5)
        assert reader.read_text.call_count == 1


def test_small_crop_opt_in_is_limited_and_cannot_supply_two_votes_with_one_slot():
    reader = ScheduledReader(PlateResult("44 H 0241", True, .9))
    reader.small_plate_reads_per_track = 1
    reader.plate_box = (0, 0, 52, 11)
    for frame in range(500):
        reader.update(1, FRAME, (0, 0, 100, 100), frame)
    assert reader.read_text.call_count == 1
    assert not reader.is_confirmed(1)
    reader.plate_box = (0, 0, 80, 20)
    reader.update(1, FRAME, (0, 0, 200, 200), 510)
    assert reader.is_confirmed(1)
