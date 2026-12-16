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
    width_range: tuple = ()
    length_range: tuple = ()
    details: str = ""
    marks: tuple = ()
    lanes: int | None = None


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
    automatic: ScaleSolution | None = None
    bounds: tuple = ()
    reference_id: str = field(init=False, default_factory=lambda: uuid4().hex)
    stamp: tuple | None = field(init=False)
    solution: ScaleSolution = field(init=False)
    matrix: tuple = field(init=False)
    inverse: tuple = field(init=False)
    assumptions = ("Düz yol yüzeyi", "Fiziksel dikdörtgen", "Sabit kamera")

    def __post_init__(self):
        super().__post_init__()
        transformer = super().to_transformer()
        _check_patch(transformer)
        refs = tuple(self.references)
        object.__setattr__(self, "references", refs)
        object.__setattr__(self, "stamp", video_stamp(self.video_path))
        if self.automatic is not None:
            result = self.automatic
            if (refs or result.status != "Tahmini" or
                    (result.width_m, result.length_m) != (self.target_width_m, self.target_length_m)):
                raise ValueError("Otomatik tahminle uyumsuz ölçüler.")
        elif refs:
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

        if self.bounds:
            project_area(self, self.bounds)

    def to_transformer(self):
        view = super().to_transformer()
        if self.bounds and hasattr(self, "inverse"):
            view.source_points = np.asarray(project_area(self, self.bounds), np.float32)
            x, y, right, bottom = self.bounds
            view.is_inside_target_area = lambda p: x <= p[0] <= right and y <= p[1] <= bottom
        return view

    @property
    def status(self):
        return self.solution.status

    @property
    def sources(self):
        if self.automatic:
            return ((self.automatic.details,),)*2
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


def _metric_ratio(view, size, vps):
    """Length/width from orthogonal directions, with principal point perturbation."""
    if len(vps) != 2:
        return None
    v = np.asarray(vps, float)
    if not np.isfinite(v).all() or np.any(abs(v[:, 2]) < 1e-8):
        return None
    xy = v[:, :2] / v[:, 2:]
    diagonal = np.linalg.norm(size)
    if np.max(np.linalg.norm(xy, axis=1)) > 10*diagonal:
        return None
    basis = np.linalg.inv(view.matrix)[:, :2]
    ratios = []
    for shift in ((0, 0), (.03, .03), (-.03, .03), (.03, -.03), (-.03, -.03)):
        c = np.asarray(size)*(.5 + np.array(shift))
        a, b = xy-c
        f2 = -a @ b
        if not (.2*diagonal)**2 < f2 < (4*diagonal)**2:
            return None
        axes = basis.copy()
        axes[:2] -= c[:, None]*axes[2]
        axes[2] *= math.sqrt(f2)
        w, l = np.linalg.norm(axes, axis=0)
        if abs(axes[:, 0] @ axes[:, 1]) > .08*w*l:
            return None
        ratios.append(l/w)
    return ratios if max(ratios) < 1.2*min(ratios) else None


def _paint(gray):
    """Rectified grid: 200 columns per width, 160 rows per length."""
    import cv2
    # Local bright ridges with darker pavement on both sides.
    f = gray.astype(float)
    ridge = (f > np.maximum(np.roll(f, 10, 1), np.roll(f, -10, 1))+18) & (f > 85)
    ridge[:, :12] = ridge[:, -12:] = False
    hit = cv2.dilate(ridge.astype('uint8'), np.ones((1, 9), 'uint8'))
    strength = hit[80:].mean(axis=0)
    marks, periods = [], []
    for x in np.argsort(-strength):
        if strength[x] < .14:
            break
        if not 80 <= x <= 320:
            continue
        if any(abs(x-m) < 24 for m in marks):
            continue
        signal = hit[:, x].astype(int)
        changes = np.diff(np.r_[0, signal, 0])
        starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
        keep = ends-starts >= 4
        starts, ends = starts[keep], ends[keep]
        if len(starts) >= 4:
            gaps = np.diff(starts)
            period = np.median(gaps)
            duty = np.median(ends[:-1]-starts[:-1])/period
            if (period >= 12 and .15 <= duty <= .42 and
                    np.mean(abs(gaps-period) <= .15*period) >= .75):
                periods.append(float(period))
                marks.append(int(x))
                continue
        if strength[x] >= .55:
            marks.append(int(x))
    return sorted(marks), periods


def estimate_scale(proposal, size, frames):
    """Scenario ranges, not statistical confidence intervals. No speed input."""
    import cv2
    from dataclasses import replace
    try:
        return _estimate_from_frames(proposal, size, frames)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, cv2.error):
        return replace(proposal, scale_estimate=ScaleSolution(
            None, None, "Belirlenemedi", details="Ölçek hesabı kararsız. Manuel ölçü girin."))


def _estimate_from_frames(proposal, size, frames):
    import cv2
    from dataclasses import replace
    view = ViewTransformer(proposal.points, 1., 1.)
    if not frames or not proposal.tracks:
        return replace(proposal, scale_estimate=ScaleSolution(None, None, "Belirlenemedi", details="İz veya kare yok"))
    h, w = frames[0].shape
    warp = np.array([[200, 0, 100], [0, 160, 160], [0, 0, 1]]) @ view.matrix @ np.diag([*(size/np.array([w,h])), 1])
    background = np.median([cv2.warpPerspective(frame, warp, (400, 320)) for frame in frames], axis=0)
    marks, periods = _paint(background)
    ratios = _metric_ratio(view, size, proposal.vanishing_points)
    notes = []
    width = length = ()
    lanes = None
    conflict = False
    # FHWA Road Diet Informational Guide, 10–12 ft urban lane scenario.
    if len(marks) >= 2:
        pitch = np.median(np.diff(marks))
        n = round(200/pitch)
        if (1 <= n <= 5 and max(abs(np.diff(marks)/pitch-1)) <= .15
                and abs(200/pitch-n) < .28 and min(abs(np.array(marks)-100)) < 20):
            lanes = n
            width = (float(3.048*200/(pitch+5)), float(3.6576*200/(pitch-5)))
            notes.append(f"{n} şerit varsayımı · 3,05–3,66 m/şerit")
    # Alternative marking cycles, not independent votes from repeated stripes.
    if periods:
        p = np.median(periods)
        conflict = np.ptp(periods) > .15*p
        length = (float(6*160/(p+2)), float(12.192*160/(p-2)))
        notes.append("Kesikli çizgi · 6–12,19 m çevrim varsayımı")
    if ratios and (width or length):
        notes.append("Dik yönler, merkezî kamera, kare piksel")
        if width:
            metric = (width[0]*min(ratios), width[1]*max(ratios))
            if length:
                metric = (max(metric[0], length[0]), min(metric[1], length[1]))
                conflict |= metric[0] > metric[1]
            length = metric
        else:
            width = (length[0]/max(ratios), length[1]/min(ratios))
    else:
        notes.append("Metrik perspektif desteği yetersiz")
    if not width:
        notes.append("Şerit aralığı doğrulanamadı")
    if not length:
        notes.append("Boyuna ölçek eksik")
    if conflict:
        width = length = ()
        notes.append("Kaynaklar uyuşmuyor")
    status = "Çelişkili" if conflict else "Tahmini" if width and length else "Belirlenemedi"
    result = ScaleSolution(*[round(sum(r)/2, 4) if r else None for r in (width, length)],
                           status, width_range=width, length_range=length,
                           details=" · ".join(notes), marks=tuple(marks), lanes=lanes)
    return replace(proposal, scale_estimate=result)


def project_area(ref, bounds):
    area = MeasurementArea(ref.reference_id, *bounds)
    x, y, r, b = bounds
    w, l = ref.target_width_m, ref.target_length_m
    if (min(area.width_m/w, area.length_m/l) < .06 or
            min(x/w, y/l, 1-r/w, 1-b/l) < -.5):
        raise ValueError("Alan çok küçük veya referans desteğinin dışında.")
    corners = np.array([[x,y,1], [r,y,1], [r,b,1], [x,b,1]]) @ np.asarray(ref.inverse).T
    z = corners[:, 2:]
    anchor = np.asarray(ref.inverse)[2] @ [w/2,l/2,1]
    if np.min(z/anchor) < .1 or np.max(z/anchor) > 5:
        raise ValueError("Ufuk çizgisine veya tekilliğe çok yakın.")
    points = corners[:, :2]/z
    if (not np.isfinite(points).all() or points.min() < -.0001 or
            np.any(points >= [ref.frame_width,ref.frame_height]) or
            np.min(np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)) < 8):
        raise ValueError("Alan görüntü dışında veya perspektif çok hassas.")
    return tuple(map(tuple, np.maximum(0, points).tolist()))


def drag_bounds(ref, original, handle, start, end):
    def world(p):
        a, b, z = np.asarray(ref.matrix) @ [*p,1]
        if abs(z) < 1e-7:
            raise ValueError("Ufuk çizgisine çok yakın.")
        return np.array([a,b])/z
    dx, dy = world(end)-world(start)
    bounds = list(original)
    for i in ((0,1),(2,1),(2,3),(0,3),(1,),(2,),(3,),(0,),(0,1,2,3))[handle]:
        bounds[i] += float((dx,dy)[i%2])
    return tuple(bounds)
