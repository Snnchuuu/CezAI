import numpy as np
import pytest

from cezai.core.exceptions import CalibrationError, VideoReadError
from cezai.ui.calibration import CalibrationData, image_rect, viewport_to_pixel
from cezai.ui.calibration_view import FirstFramePipeline
from cezai.vision.video_reader import VideoReader


POINTS = ((10, 10), (90, 10), (90, 90), (10, 90))


def test_calibration_preserves_order_and_uses_existing_transformer():
    data = CalibrationData("synthetic.mp4", 100, 100, POINTS, 8, 40)
    transformer = data.to_transformer()
    assert np.allclose(transformer.transform_points(list(POINTS)), [(0, 0), (8, 0), (8, 40), (0, 40)])
    assert data.source_points == POINTS
    assert data.target_width_m == 8 and data.target_length_m == 40


@pytest.mark.parametrize("points", [
    ((10, 10), (90, 90), (90, 10), (10, 90)),  # crossed
    ((10, 10), (20, 20), (30, 30), (40, 40)),  # collinear
    ((10, 10), (90, 10), (90, 10), (10, 90)),  # repeated
    ((10, 10), (90, 10), (40, 40), (10, 90)),  # concave
    ((-1, 10), (90, 10), (90, 90), (10, 90)),
    ((10, 10), (100, 10), (90, 90), (10, 90)),
    ((float("nan"), 10), (90, 10), (90, 90), (10, 90)),
    ((10, 10), (90, 10), (90, 90)),
])
def test_invalid_points_are_rejected(points):
    with pytest.raises(CalibrationError):
        CalibrationData("synthetic.mp4", 100, 100, points, 8, 40)


@pytest.mark.parametrize("width,length", [(0, 40), (-1, 40), (8, 0), (8, -1),
    (float("nan"), 40), (8, float("inf")), (True, 40)])
def test_invalid_dimensions(width, length):
    with pytest.raises(CalibrationError):
        CalibrationData("synthetic.mp4", 100, 100, POINTS, width, length)


def test_letterbox_conversion_and_outside_boundaries():
    assert image_rect(1000, 1000, 1920, 1080) == (0, 218.75, 1000, 562.5)
    assert viewport_to_pixel(500, 500, 1000, 1000, 1920, 1080) == (960, 540)
    assert viewport_to_pixel(0, 218.75, 1000, 1000, 1920, 1080) == (0, 0)
    assert viewport_to_pixel(500, 100, 1000, 1000, 1920, 1080) is None
    assert viewport_to_pixel(1000, 500, 1000, 1000, 1920, 1080) is None
    assert viewport_to_pixel(500, 781.25, 1000, 1000, 1920, 1080) is None
    assert viewport_to_pixel(500, 250, 1000, 500, 100, 100) == (50, 50)
    assert viewport_to_pixel(100, 250, 1000, 500, 100, 100) is None


def test_invalid_homography_matrix_is_rejected(monkeypatch):
    import cezai.vision.homography as module
    monkeypatch.setattr(module.cv2, "getPerspectiveTransform", lambda *args: np.zeros((3, 3)))
    with pytest.raises(CalibrationError):
        CalibrationData("synthetic.mp4", 100, 100, POINTS, 8, 40)


def test_first_frame_reader_closes_on_success_failure_and_consumer_close():
    class Reader:
        def __init__(self):
            self.closed = 0
            self.fail = False
        def get_frame(self, index):
            assert index == 0
            if self.fail:
                raise VideoReadError("decode failed")
            return np.zeros((10, 10, 3), np.uint8)
        def release(self):
            self.closed += 1
    for failure in (False, True):
        reader = Reader()
        reader.fail = failure
        pipeline = FirstFramePipeline("synthetic.mp4", lambda path: reader)
        if failure:
            with pytest.raises(VideoReadError):
                list(pipeline.run(should_stop=lambda: False))
        else:
            frames = pipeline.run(should_stop=lambda: False)
            assert next(frames).frame_idx == 0
            frames.close()
        assert reader.closed == 1


def test_reader_constructor_releases_capture_when_fps_is_invalid(monkeypatch, tmp_path):
    from unittest.mock import Mock
    import cezai.vision.video_reader as module
    path = tmp_path / "synthetic.mp4"
    path.touch()
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.return_value = 0
    monkeypatch.setattr(module.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(VideoReadError):
        VideoReader(str(path))
    capture.release.assert_called_once()
