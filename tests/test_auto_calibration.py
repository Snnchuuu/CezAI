from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cezai.vision.auto_calibration import (
    _distinct, _edge_sample, _sensitivity, _window, _motion_vp, _persistent, _spans_corridor,
    _line, _propose, _static, _tracks, suggest_calibration,
)


def road():
    edges = np.array([[[350, 100], [250, 450]], [[450, 100], [550, 450]],
                      [[320, 120], [480, 120]], [[240, 430], [560, 430]]], float)
    trace = [(i, 400, 100 + i * 10, .9, 90) for i in range(36)]
    return edges, trace


def test_perspective_and_dwell():
    edges, trace = road()
    segments = list(edges)
    result = _propose(_tracks({1: trace}), segments, [800, 500], np.array([.5, .5]), 36, 30)
    assert result.confidence == "Orta"
    assert result.tracks == 1 and result.dwell_frames[0] >= 30
    assert len(result.lines) == 4
    assert result.points[0] == pytest.approx((688.5714, 240), abs=.01)
    assert len(result.vanishing_points) == 2
    assert not _persistent([])[0]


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
    monkeypatch.setattr(ac, "_propose", lambda *args, **kwargs: ac.CalibrationSuggestion(
        points=((1, 1), (4, 1), (4, 5), (1, 5)), confidence="Orta", tracks=3))
    result = suggest_calibration("test", None, should_stop=lambda: False,
                                 reader_factory=lambda _: nullcontext(reader),
                                 tracker_factory=lambda _: SimpleNamespace(track=lambda f: []))
    assert result.tracks == 3 and calls == [0, 190]


def test_transient_truck_edge_and_partial_occlusion():
    image = np.full((500, 800), 110, np.uint8)
    cv2.line(image, (50, 100), (600, 100), 235, 3)
    truck = image.copy()
    cv2.line(truck, (100, 250), (550, 390), 250, 4)
    mask = np.full_like(image, 255)
    hidden = mask.copy()
    hidden[:, 300:450] = 0
    a = _window([_edge_sample(truck, mask)] * 3)
    b = _window([_edge_sample(image, hidden)] * 2 + [_edge_sample(image, mask)] * 3)
    assert not _persistent([a])[0]
    segments, evidence = _persistent([a, b])
    assert segments and all(abs(seg[:, 1] - 100).max() < 5 for seg in segments)
    assert all(len(evidence[id(seg)][1]) == 2 for seg in segments)


def test_no_mirrored_side_or_unrelated_approach():
    edges, trace = road()
    traces = [np.array([(i, 400 + k * (i + 10), 100 + i * 10, .9, 60)
                        for i in range(36)]) for k in (-1, 0, 1)]
    result = _propose(traces, list(edges[1:]), [800, 500], np.ones(2), 36, 30)
    assert not result.points and result.rejected
    other = np.asarray(trace, float)
    opposite = other[::-1].copy()
    result = _propose([other, opposite], list(edges), [800, 500], np.ones(2), 36, 30)
    assert result.tracks == 1


def test_cross_window_continuation_and_sensitivity():
    _, trace = road()
    a, b = np.array(trace[:16]), np.array(trace[16:])
    assert len(_distinct([a, b])) == 1
    b[:, 1] += 150
    assert len(_distinct([a, b])) == 2
    square = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], float)
    assert _sensitivity(square, np.ones(2)) < .03
    assert _sensitivity(square / 20, np.ones(2)) > .1


@pytest.mark.parametrize("shift", [0, 28, -28])
def test_projected_reference_and_top_three(shift):
    edges, trace = road()
    segments = list(edges) + [np.array([[200., y], [600., y]]) for y in (180, 240, 300, 370)]
    for seg in segments:
        seg[:, 0] += shift
    result = _propose([np.array(trace, float) + [0, shift, 0, 0, 0]], segments,
                      [800, 500], np.ones(2), 36, 30)
    expected = np.array([[350-100/17.5, 120], [450+100/17.5, 120],
                         [450+330/3.5, 430], [350-330/3.5, 430]]) + [shift, 0]
    assert len(result.alternatives) == 3
    assert np.max(np.linalg.norm(result.points - expected, axis=1)) < .01
    vx, vy, vw = result.vanishing_points[0]
    assert (vx/vw, vy/vw) == pytest.approx((400 + shift, -75))
    assert abs(result.vanishing_points[1][2]) < 1e-8


@pytest.mark.parametrize("shift,near", [(0, 150), (30, 180), (-20, 125)])
def test_noisy_road_projection(shift, near):
    image = np.full((500, 800), 115, np.uint8)
    corners = np.array([[350, 100], [450, 100], [400+near, 450], [400-near, 450]]) + [shift, 0]
    cv2.polylines(image, [np.int32(corners)], True, 228, 3)
    windows = []
    for window in range(4):
        samples = []
        for j in range(6):
            noise = np.random.default_rng(window*6+j).normal(0, 2, image.shape).astype(np.int16)
            mask = np.full_like(image, 255)
            x = 80 + window * 160
            mask[220:275, x:x+130] = 0
            samples.append(_edge_sample(cv2.add(image, noise, dtype=cv2.CV_8U), mask))
        windows.append(_window(samples))
    segments, evidence = _persistent(windows)
    trace = np.array([(i, 400+shift, 100+i*10, .9, 90) for i in range(36)])
    result = _propose([trace], segments, [800, 500], np.ones(2), 36, 30, evidence)
    quad = np.asarray(result.points)
    assert result.confidence == "Orta"
    assert np.max(np.linalg.norm(quad - corners, axis=1)) < 6
    vp = np.array([400+shift, 100-50*350/(near-50), 1.])
    for side in (quad[[0, 3]], quad[[1, 2]]):
        assert abs(_line(side) @ vp) / np.linalg.norm(side.mean(0) - vp[:2]) < np.sin(np.deg2rad(1))
