from dataclasses import replace

import numpy as np
import pytest

from cezai.ui.physical_scale import (
    GeometryPlane, ReferenceCalibration, ScaleSolution, bounded_drag, project_area,
)

QUAD = ((400, 400), (600, 400), (600, 600), (400, 600))


@pytest.mark.parametrize("width,length", [(4, 30), (4, None), (None, 30), (None, None)])
def test_expand_and_clip(width, length):
    plane = GeometryPlane(QUAD, 1000, 1000, ScaleSolution(width, length, "Belirlenemedi"))
    original = plane.matrix
    for i in range(9):
        x, y = ((-100, -100), (1100, -100), (1100, 1100), (-100, 1100),
                (500, -100), (1100, 500), (500, 1100), (-100, 500), (1100, 500))[i]
        bounds, points = bounded_drag(plane, plane.bounds, i, (500, 500), (x, y))
        assert min(bounds) < -.5 or max(bounds) > 1.5
        pixels = np.asarray(points)
        assert pixels.min() >= -.001 and pixels.max() < 1000
        assert pixels.min() < .1 or pixels.max() > 999.9
        active = plane.active(bounds)
        assert (active.width_m is None) == (width is None)
        assert (active.length_m is None) == (length is None)
        if i == 8:
            if width:
                assert active.width_m == pytest.approx(width, abs=1e-12)
            if length:
                assert active.length_m == pytest.approx(length, abs=1e-12)
        assert plane.matrix == original


def test_outlying_recording_gate():
    ref = ReferenceCalibration("video", 1000, 1000, QUAD, 4, 30)
    outside = replace(ref, bounds=(-4, -30, 8, 60))
    assert outside.status == "Tahmini"
    assert replace(outside, bounds=(0, 0, 4, 30)).status == "Doğrulanmış"
    assert ref.matrix == outside.matrix
    for invalid in [(0, 0, np.nan, 1), (0, 0, 1000, 1), (2, 2, 1, 1)]:
        with pytest.raises(ValueError):
            project_area(ref, invalid)
