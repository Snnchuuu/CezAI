"""Physical references on an explicitly assumed rectangular road plane."""
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4
import math

import numpy as np

from cezai.ui.calibration import CalibrationData
from cezai.vision.homography import ViewTransformer


@dataclass(frozen=True)
class PhysicalReference:
    start: tuple
    end: tuple
    distance_m: float
    source: str
    verified: bool = False
    on_road: bool = True

    def __post_init__(self):
        for name in ("start", "end"):
            point = tuple(map(float, getattr(self, name)))
            if len(point) != 2 or not np.isfinite(point).all():
                raise ValueError("Geçersiz referans noktası.")
            object.__setattr__(self, name, point)
        if (self.on_road is not True or type(self.verified) is not bool
                or not isinstance(self.source, str) or not self.source.strip()
                or isinstance(self.distance_m, bool) or not 0 < self.distance_m <= 100000):
            raise ValueError("Kaynak, pozitif mesafe ve aynı yol düzleminde iki nokta gerekiyor.")
        object.__setattr__(self, "distance_m", float(self.distance_m))


@dataclass(frozen=True)
class ScaleSolution:
    width_m: float | None
    length_m: float | None
    status: str
    residuals: tuple = ()
    condition: float = math.inf


def _check_patch(view):
    # A convex but nearly collapsed quad can still have an invertible H.
    p = view.source_points.astype(float)
    edges = np.roll(p, -1, axis=0) - p
    normal = edges[:, ::-1] * [-1, 1]
    altitudes = np.abs(normal @ p.T - (normal*p).sum(axis=1)[:, None])
    altitudes /= np.linalg.norm(edges, axis=1)[:, None]
    if np.sort(altitudes, axis=1)[:, 2].min() < 8:
        raise ValueError("Dörtgen çok dar. Daha geniş bir yol bölgesi seçin.")


def solve_scale(points, references):
    """Fit squared dimensions. Normalize each equation for relative distance error."""
    view = ViewTransformer(points, 1., 1.)
    _check_patch(view)
    refs = tuple(references)
    if not refs:
        return ScaleSolution(None, None, "Belirlenemedi")
    pairs = np.array([(r.start, r.end) for r in refs])
    if np.min(np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)) < 8:
        raise ValueError("Referans çok kısa. En az 8 piksel aralıklı noktalar seçin.")
    h = view.matrix
    divisor = pairs @ h[2, :2] + h[2, 2]
    base = view.source_points[0] @ h[2, :2] + h[2, 2]
    if np.any(divisor*np.sign(base) < 1e-7):
        raise ValueError("Ufuk çizgisine yakın veya yol dışında referans.")
    uv = np.array(view.transform_points(pairs.reshape(-1, 2).tolist())).reshape(-1, 2, 2)
    # Avoid horizon crossings and extrapolation beyond the assumed ground patch.
    if not np.isfinite(uv).all() or uv.min() < -1e-5 or uv.max() > 1.00001:
        raise ValueError("Yol referansını dörtgen içinde seçin.")
    d = np.array([r.distance_m for r in refs])
    a = (uv[:, 1] - uv[:, 0]) ** 2
    if np.min(a.sum(axis=1)) < 1e-12 or d.min() < .0001:
        raise ValueError("Referans çözünürlüğü yetersiz.")
    design = a / d[:, None]**2
    squared, _, rank, singular = np.linalg.lstsq(design, np.ones(len(d)), rcond=1e-7)
    condition = float(singular[0]/singular[1]) if rank == 2 else math.inf
    if rank == 2 and (condition > 1000 or squared.min() <= 0):
        return ScaleSolution(None, None, "Çelişkili", condition=condition)
    residual = np.sqrt(a @ squared) - d
    errors = tuple(map(float, residual))
    if np.max(abs(residual)/d) > .05:
        return ScaleSolution(None, None, "Çelişkili", errors, condition)
    if rank < 2:
        axis = int(np.argmax(a.sum(axis=0)))
        known = [None, None]
        if np.all(a[:, 1-axis] <= 1e-12*a[:, axis]):
            known[axis] = math.sqrt(squared[axis])
        return ScaleSolution(*known, "Belirlenemedi", errors, condition)
    # Local relative sensitivity to one pixel at any reference endpoint.
    # Differentiate normalized squared distances through the existing H.
    jac = (h[:2, :2] - uv[..., None]*h[2, :2]) / divisor[..., None, None]
    delta = uv[:, 1] - uv[:, 0]
    gradient = np.einsum("ni,neij->nej", delta*squared, jac) / d[:, None, None]**2
    sensitivity = np.abs(np.linalg.pinv(design)/squared[:, None]) * np.linalg.norm(gradient, axis=2).max(axis=1)
    if not np.isfinite(sensitivity).all() or sensitivity.max() > .10:
        raise ValueError("Bir piksel değişim ölçeği aşırı etkiliyor. Daha uzun ve farklı yönlerde referans seçin.")
    if squared.max() > 100000**2 or squared.min() < .0001**2:
        raise ValueError("Ölçü giriş aralığı dışında.")
    return ScaleSolution(*map(float, np.sqrt(squared)),
                         "Doğrulanmış" if all(r.verified for r in refs) else "Tahmini",
                         errors, condition)


def video_stamp(path):
    try:
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class ReferenceCalibration(CalibrationData):
    references: tuple[PhysicalReference, ...] = ()
    geometry_confidence: str = "Manuel"
    manual_estimate: bool = False
    reference_id: str = field(init=False, default_factory=lambda: uuid4().hex)
    stamp: tuple | None = field(init=False)
    solution: ScaleSolution = field(init=False)
    matrix: tuple = field(init=False)
    inverse: tuple = field(init=False)
    assumptions = ("Düz yol yüzeyi", "Fiziksel dikdörtgen", "Sabit kamera")

    def __post_init__(self):
        super().__post_init__()
        transformer = self.to_transformer()
        _check_patch(transformer)
        refs = tuple(self.references)
        object.__setattr__(self, "references", refs)
        object.__setattr__(self, "stamp", video_stamp(self.video_path))
        if refs:
            result = solve_scale(self.source_points, refs)
            if result.status not in ("Tahmini", "Doğrulanmış") or not np.allclose(
                    [result.width_m, result.length_m], [self.target_width_m, self.target_length_m],
                    rtol=0, atol=1e-8):
                raise ValueError("Ölçüler fiziksel referanslarla uyuşmuyor.")
        else:
            result = ScaleSolution(self.target_width_m, self.target_length_m,
                                   "Tahmini" if self.manual_estimate else "Doğrulanmış")
        object.__setattr__(self, "solution", result)
        h = transformer.matrix
        for name, matrix in (("matrix", h), ("inverse", np.linalg.inv(h))):
            object.__setattr__(self, name, tuple(map(tuple, matrix.tolist())))

    @property
    def status(self):
        return self.solution.status

    @property
    def sources(self):
        if not self.references:
            source = "Manuel tahmin" if self.manual_estimate else "Manuel gerçek ölçü"
            return (source,), (source,)
        view = ViewTransformer(self.source_points, 1., 1.)
        return tuple(tuple(r.source for r in self.references
                           if abs(view.transform_point(r.start)[axis] -
                                  view.transform_point(r.end)[axis]) > 1e-6) for axis in range(2))


@dataclass(frozen=True)
class MeasurementArea:
    reference_id: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self):
        if (not self.reference_id or not np.isfinite([self.x_min, self.x_max, self.y_min, self.y_max]).all()
                or self.x_min >= self.x_max or self.y_min >= self.y_max):
            raise ValueError("Geçersiz ölçüm alanı.")

    @property
    def width_m(self):
        return self.x_max - self.x_min

    @property
    def length_m(self):
        return self.y_max - self.y_min
