from types import SimpleNamespace

import numpy as np
import pytest

from cezai.vision.auto_calibration import (
    _motion_vp, _persistent, _spans_corridor, _line, _propose, _static, _tracks, suggest_calibration,
)


def road():
    edges = np.array([[[350, 100], [250, 450]], [[450, 100], [550, 450]],
                      [[320, 120], [480, 120]], [[240, 430], [560, 430]]], float)
    trace = [(i, 400, 100 + i * 10, .9, 90) for i in range(36)]
    return edges, trace


def test_perspective_and_dwell():
    edges, trace = road()
    segments = _persistent([edges, edges + 1])
    result = _propose(_tracks({1: trace}), segments, [800, 500], np.array([.5, .5]), 36, 30)
    assert result.confidence == "Orta"
    assert result.tracks == 1 and result.dwell_frames[0] >= 30
    assert len(result.lines) == 4
    assert result.points[0] == pytest.approx((688.5714, 240), abs=.01)
    assert len(result.vanishing_points) == 2
    assert not _persistent([edges])


def test_no_motion_no_edges_and_duplicate_tracks():
    edges, trace = road()
    parked = [(i, 400, 400, .9, 90) for i in range(36)]
    jump = trace[:15] + [(i, 400, y + 100, c, w) for i, x, y, c, w in trace[15:]]
    assert not _tracks({1: parked, 2: jump, 3: trace[:5]})
    traces = _tracks({1: trace, 2: trace})
    assert len(traces) == 1
    assert not _propose(traces, [], [800, 500], np.ones(2), 36, 30).points
    assert not _propose([], edges, [800, 500], np.ones(2), 36, 30).points
    assert _propose(traces, edges[:2], [800, 500], np.ones(2), 36, 30).confidence == "Düşük"


def test_camera_motion_or_no_texture():
    image = np.random.default_rng(12).integers(0, 255, (400, 720), np.uint8)
    mask = np.full_like(image, 255)
    assert not _static(image, image, mask)
    assert _static(image, np.roll(image, 12, axis=1), mask)
    assert _static(mask, mask, mask)


@pytest.mark.parametrize("mode", ["cancel", "error", "budget"])
def test_bounded_job_releases_reader(mode):
    steps, closed, trackers = [], [], []
    image = np.random.default_rng(1).integers(0, 255, (360, 640, 3), np.uint8)

    class Reader:
        width, height, fps, frame_count = 640, 360, 10, 9000

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def read_frames(self, start_frame, max_frames):
            for idx in range(start_frame, start_frame + max_frames):
                yield idx, image

    def track(frame):
        if mode == "error":
            raise RuntimeError("test")
        return []

    def factory(_):
        trackers.append(1)
        return SimpleNamespace(track=track)

    def run():
        return suggest_calibration("test", None, should_stop=lambda: mode == "cancel" and len(steps) >= 3,
                                   progress=lambda n, total: steps.append(n),
                                   reader_factory=lambda _: Reader(), tracker_factory=factory)

    if mode == "error":
        with pytest.raises(RuntimeError):
            run()
    elif mode == "cancel":
        assert run() is None and len(steps) == 3
    else:
        assert not run().points
        assert len(steps) == 120 and len(trackers) == 4
    assert closed == [True]


def test_independent_motion_consensus_and_short_cross_edge():
    edges, _ = road()
    traces = [np.array([(i, 400 + k * (i + 10), 100 + i * 10, .9, 60)
                        for i in range(36)]) for k in (-2, 0, 2)]
    vp = _motion_vp(traces)
    assert vp[:2] / vp[2] == pytest.approx([400, 0], abs=.001)
    assert _motion_vp(traces[:2]) is None
    assert not _spans_corridor(np.array([[390, 120], [410, 120]]), *map(_line, edges[:2]))


def test_early_finish_after_sufficient_tracks(monkeypatch):
    import cezai.vision.auto_calibration as ac
    from contextlib import nullcontext

    image = np.random.default_rng(3).integers(0, 255, (360, 640, 3), np.uint8)
    calls = []

    def frames(start_frame, max_frames):
        calls.append(start_frame)
        for i in range(max_frames):
            yield i, image

    reader = SimpleNamespace(width=640, height=360, fps=10, frame_count=600, read_frames=frames)
    monkeypatch.setattr(ac, "_propose", lambda *args: ac.CalibrationSuggestion(
        points=((1, 1), (4, 1), (4, 5), (1, 5)), confidence="Orta", tracks=3))
    result = suggest_calibration("test", None, should_stop=lambda: False,
                                 reader_factory=lambda _: nullcontext(reader),
                                 tracker_factory=lambda _: SimpleNamespace(track=lambda f: []))
    assert result.tracks == 3 and calls == [0]
