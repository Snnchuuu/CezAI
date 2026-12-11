"""Calibration data and viewport geometry; homography stays in ViewTransformer."""

from dataclasses import dataclass
import math
from pathlib import Path

from cezai.core.exceptions import CalibrationError
from cezai.vision.homography import ViewTransformer


def image_rect(view_width: float, view_height: float, image_width: int,
               image_height: int) -> tuple[float, float, float, float]:
    """Centered aspect-fit rectangle in logical widget coordinates."""
    if not all(math.isfinite(value) and value > 0 for value in (view_width, view_height, image_width, image_height)):
        raise ValueError("Görüntü ve gösterim boyutları pozitif olmalıdır.")
    # Keep the limiting edge exact so floating-point drift cannot admit a margin click.
    if view_width / image_width <= view_height / image_height:
        width, height = view_width, view_width * image_height / image_width
    else:
        width, height = view_height * image_width / image_height, view_height
    return (view_width - width) / 2, (view_height - height) / 2, width, height


def viewport_to_pixel(x: float, y: float, view_width: float, view_height: float,
                      image_width: int, image_height: int) -> tuple[float, float] | None:
    left, top, width, height = image_rect(view_width, view_height, image_width, image_height)
    if not (left <= x < left + width and top <= y < top + height):
        return None
    return (x - left) * image_width / width, (y - top) * image_height / height


@dataclass(frozen=True)
class CalibrationData:
    video_path: str
    frame_width: int
    frame_height: int
    source_points: tuple[tuple[float, float], ...]
    target_width_m: float
    target_length_m: float

    def __post_init__(self) -> None:
        for dimension in (self.frame_width, self.frame_height):
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
                raise CalibrationError("Video kare boyutları pozitif tam sayı olmalıdır.")
        for measure in (self.target_width_m, self.target_length_m):
            if isinstance(measure, bool) or not isinstance(measure, (int, float)) or not math.isfinite(measure) or measure <= 0:
                raise CalibrationError("Yol genişliği ve uzunluğu sonlu, pozitif metre değerleri olmalıdır.")
        try:
            points = tuple(tuple(float(value) for value in point) for point in self.source_points)
        except (ValueError, TypeError):
            raise CalibrationError("Dört adet (x, y) noktası gerekiyor.") from None
        if len(points) != 4 or any(len(point) != 2 for point in points):
            raise CalibrationError("Dört adet (x, y) noktası gerekiyor.")
        if len(set(points)) != 4:
            raise CalibrationError("Referans noktaları birbirinden farklı olmalıdır.")
        for x, y in points:
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < self.frame_width and 0 <= y < self.frame_height):
                raise CalibrationError("Referans noktaları orijinal video karesinin içinde olmalıdır.")
        if not self.video_path:
            raise CalibrationError("Kalibrasyon bir videoya bağlı olmalıdır.")
        object.__setattr__(self, "source_points", points)
        object.__setattr__(self, "video_path", str(Path(self.video_path).resolve()))
        # Delegate geometric/matrix validation to the team's existing algorithm.
        self.to_transformer()

    def to_transformer(self) -> ViewTransformer:
        return ViewTransformer(self.source_points, self.target_width_m, self.target_length_m)
