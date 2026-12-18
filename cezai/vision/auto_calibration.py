"""Bounded road proposals with optional post-processing of sampled frames."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from cezai.core.exceptions import CalibrationError
from cezai.vision.detector import VehicleDetector
from cezai.vision.homography import ViewTransformer
from cezai.vision.tracker import VehicleTracker
from cezai.vision.video_reader import VideoReader


@dataclass(frozen=True)
class CalibrationSuggestion:
    points: tuple = ()
    confidence: str = "Yetersiz"
    reason: str = ""
    tracks: int = 0
    lines: tuple = ()
    dwell_frames: tuple = ()
    vanishing_points: tuple = ()
    frames: int = 0
    fps: float = 0.0
    alternatives: tuple = ()
    rejected: tuple = ()
    trace_count: int = 0
    edge_count: int = 0
    scale_estimate: object | None = None
    optimal: tuple = ()
    metrics: tuple = ()


# Work at a common image diagonal. All distances below are in these units.
DIAGONAL = 1000
MAX_WINDOWS = 4
MAX_FRAMES = 90


def _static(first, current, mask):
    corners = cv2.goodFeaturesToTrack(first, 350, .012, 10, mask=mask)
    if corners is None or len(corners) < 20:
        return "Sabit arka plan için yeterli köşe yok."
    moved, ok, err = cv2.calcOpticalFlowPyrLK(first, current, corners, None)
    valid = (ok.ravel() == 1) & (err.ravel() < 22)
    a, b = corners[valid, 0], moved[valid, 0]
    if len(a) < 18:
        return "Kamera sabitliği doğrulanamadı."
    matrix, inliers = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=2.5)
    if matrix is None or inliers.sum() < max(15, .55 * len(a)):
        return "Arka plan hareketi tutarsız."
    spread = np.ptp(a[inliers.ravel() > 0], axis=0)
    if np.any(spread < .25 * np.array(first.shape[::-1])):
        return "Arka plan desteği dar bir bölgede."
    h, w = first.shape
    probes = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=float)
    if np.max(np.linalg.norm(probes @ matrix[:, :2].T + matrix[:, 2] - probes, axis=1)) > 4:
        return "Kamera hareketi veya yakınlaştırma algılandı."
    return ""


def _tracks(history):
    """Reject fragments, stationary objects, ID jumps, turns and concurrent duplicates."""
    accepted = []
    for observations in history.values():
        data = np.asarray(observations)
        for part in np.split(data, np.flatnonzero(np.diff(data[:, 0]) != 1) + 1):
            if len(part) < 10 or np.median(part[:, 3]) < .5:
                continue
            xy = part[:, 1:3]
            steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            span = np.linalg.norm(xy[-1] - xy[0])
            if span < max(55, .6 * np.median(part[:, 4])) or steps.max() > max(30, 6 * np.median(steps)):
                continue
            smooth = np.mean([xy[:-2], xy[1:-1], xy[2:]], axis=0)
            if np.linalg.norm(smooth[-1] - smooth[0]) < .90 * np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum():
                continue
            dx, dy, x, y = cv2.fitLine(xy.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
            if np.percentile(abs((xy - [x, y]) @ [-dy, dx]), 90) > max(4, .055 * span):
                continue
            duplicate = False
            for prev in accepted:
                _, i, j = np.intersect1d(part[:, 0], prev[:, 0], return_indices=True)
                if len(i) >= 5 and np.median(np.linalg.norm(xy[i] - prev[j, 1:3], axis=1)) < 10:
                    duplicate = True
                    break
            if not duplicate:
                accepted.append(part)
    return sorted(accepted, key=lambda t: -len(t))[:48]


def _line(segment):
    a, b = segment
    dx, dy = b - a
    return np.array([-dy, dx, dy * a[0] - dx * a[1]]) / np.hypot(dx, dy)


def _intersect(a, b):
    p = np.cross(a, b)
    return p[:2] / p[2] if abs(p[2]) > 1e-7 else None


def _vp_error(vp, lines, centers):
    # Angular residual (sine), also valid for a vanishing point at infinity.
    rays = vp[:2] - centers * vp[2]
    return abs(lines @ vp) / np.maximum(np.linalg.norm(rays, axis=-1), 1e-9)


def _edge_sample(gray, mask):
    """Unpainted joints and curbs can have much lower contrast than paint."""
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 18, 48)
    visible = (mask > 0) & (cv2.blur(edges, (15, 15)) <= 52)
    return (edges > 0) & visible, visible


def _window(samples):
    hits, seen = np.sum(samples, axis=0, dtype=np.uint8)
    # Occlusions are missing observations, not evidence against an edge.
    return (hits >= 2) & (hits * 2 >= seen), seen >= 2


def _persistent(windows):
    """Detect on the union of visible road fragments, then check each window."""
    if len(windows) < 2:
        return [], {}
    hits, seen = np.sum(windows, axis=0, dtype=np.uint8)
    stable = ((hits >= 2) & (2 * hits >= seen)).astype(np.uint8)
    raw = cv2.HoughLinesP(stable, 1, np.pi / 360, 25, minLineLength=40, maxLineGap=12)
    if raw is None or not raw.size:
        return [], {}
    kernel = np.ones((3, 3), np.uint8)
    support = cv2.dilate(stable, kernel)
    segments = sorted(raw.reshape(-1, 2, 2).astype(float),
                      key=lambda x: -np.linalg.norm(x[1] - x[0]))[:300]
    a, b = np.stack(segments).transpose(1, 0, 2)
    x, y = np.rint(np.linspace(a, b, 64)).astype(int).transpose(2, 0, 1)
    coverage = support[y, x].mean(axis=0)
    votes = np.array([cv2.dilate(h.astype(np.uint8), kernel)[y, x].mean(axis=0)
                      for h, _ in windows])
    result, evidence = [], {}
    for i, seg in enumerate(segments):
        good = votes[:, i] >= .55
        if coverage[i] < .82 or good.sum() < 2:
            continue
        line = _line(seg)
        if any(np.max(abs(prev @ line[:2] + line[2])) < 4 and
               np.linalg.norm(prev.mean(0) - seg.mean(0)) < np.linalg.norm(seg[1] - seg[0])
               for prev in result):
            continue
        result.append(seg)
        evidence[id(seg)] = (float(coverage[i]), tuple(np.flatnonzero(good).tolist()))
        if len(result) >= 140:
            break
    return _merge(result, evidence)


def _merge(segments, support):
    """Bridge small gaps in collinear curb, paint or joint fragments with common time support."""
    merged, evidence = [], {}
    for seg in segments:
        direction = seg[1] - seg[0]
        length = np.linalg.norm(direction)
        direction /= length
        line = _line(seg)
        coverage, windows = support[id(seg)]
        for i, other in enumerate(merged):
            if np.max(abs(other @ line[:2] + line[2])) > 4:
                continue
            bounds = (other - seg[0]) @ direction
            gap = max(0, min(bounds) - length, -max(bounds))
            if gap > .45 * min(length, np.ptp(bounds)):
                continue
            old, times = evidence[id(other)]
            common = tuple(sorted(set(times).intersection(windows)))
            if len(common) < 2:
                continue
            joined = np.vstack([seg, other])
            pos = joined @ direction
            end = joined[[np.argmin(pos), np.argmax(pos)]]
            evidence.pop(id(other))
            merged[i] = end
            evidence[id(end)] = (min(old, coverage) * (1 - gap / np.ptp(pos)), common)
            break
        else:
            merged.append(seg)
            evidence[id(seg)] = coverage, windows
    return merged, evidence


def _distinct(traces):
    """Do not pool discontinuous samples, or count plausible continuations twice."""
    kept = []
    for t in sorted(traces, key=lambda x: x[0, 0]):
        for prev in reversed(kept):
            gap = t[0, 0] - prev[-1, 0]
            if not 0 < gap <= min(30, len(prev)):
                continue
            v = (prev[-1, 1:3] - prev[-5, 1:3]) / 4
            w = (t[4, 1:3] - t[0, 1:3]) / 4
            delta = t[0, 1:3] - prev[-1, 1:3] - gap * v
            if v @ w > 0 and np.linalg.norm(delta) < .45 * t[0, 4]:
                break
        else:
            kept.append(t)
    return sorted(kept, key=lambda t: -len(t))


def _longest_run(inside):
    indices = np.flatnonzero(inside)
    return max(map(len, np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)))


def _motion_vp(traces):
    """Consensus over pairs of spatially distinct paths, refined in homogeneous coordinates."""
    if len(traces) < 3:
        return None
    lines = np.array([_line(t[[0, -1], 1:3]) for t in traces])
    centers = np.array([np.mean(t[:, 1:3], axis=0) for t in traces])
    best = None
    for i, j in combinations(range(min(len(lines), 24)), 2):
        if abs(lines[i] @ np.r_[centers[j], 1]) < 30:
            continue
        vp = np.cross(lines[i], lines[j])
        errors = _vp_error(vp, lines, centers)
        keep = errors < .085
        if keep.sum() < max(3, .55 * len(traces)):
            continue
        score = (keep.sum(), -np.median(errors))
        if best is None or score > best[0]:
            best = score, keep
    if best is None:
        return None
    normalized = lines[best[1]] * [DIAGONAL, DIAGONAL, 1]
    vp = np.linalg.svd(normalized, full_matrices=False)[2][-1] * [DIAGONAL, DIAGONAL, 1]
    return vp if np.mean(_vp_error(vp, lines, centers) < .10) >= .55 else None


def _spans_corridor(segment, left, right):
    line = _line(segment)
    a, b = _intersect(line, left), _intersect(line, right)
    if a is None or b is None:
        return False
    span = b - a
    if span @ span < 26 ** 2:
        return False
    lo, hi = sorted((segment - a) @ span / (span @ span))
    return min(1., hi) - max(0., lo) >= .60


def _scene_normal(segments, size, vp):
    """Low-confidence roll hint for near-axial views, never a physical reference."""
    if vp is None or abs(vp[2]) < 1e-7 or abs(vp[0] / vp[2] - size[0] / 2) > .12 * size[0]:
        return None
    slopes = [dy / dx for dx, dy in (s[1] - s[0] for s in segments) if abs(dy) < .10 * abs(dx)]
    if len(slopes) < 3 or np.std(slopes) > .05:
        return None
    return np.array([-np.median(slopes), 1.])


def _candidate(track, segments, traces, size, motion_vp, rejected, hint):
    """Fit a corridor around a moving trace, requiring visible support on both sides."""
    xy = track[:, 1:3]
    center = np.median(xy, axis=0)
    axis = xy[-1] - xy[0]
    axis /= np.linalg.norm(axis)
    if axis[1] < 0:
        axis *= -1
    across = np.array([axis[1], -axis[0]])
    depth = (xy - center) @ axis
    lo, hi = np.percentile(depth, [5, 95])
    width = np.median(track[:, 4])
    sides, transverse = [[], []], []
    if motion_vp is not None and _vp_error(
            motion_vp, _line(xy[[0, -1]]), center) > .12:
        rejected["hareket yönü uyuşmuyor"] += 1
        return
    for seg in segments:
        line = _line(seg)
        segment_depth = (seg - center) @ axis
        # Oblique views can project a perpendicular seam at an acute angle.
        # Check actual corridor coverage and a second seam before trusting it.
        if abs(line[:2] @ axis) > .55:
            if abs((seg.mean(axis=0) - center) @ across) < max(90, width * 1.6):
                transverse.append((-(line[:2] @ center + line[2]) / (line[:2] @ axis), seg))
            continue
        if abs(line[:2] @ axis) > .50:
            continue
        if motion_vp is not None and _vp_error(motion_vp, line, seg.mean(axis=0)) > .09:
            continue
        offset = -(line[:2] @ center + line[2]) / (line[:2] @ across)
        if not max(9, .23 * width) < abs(offset) < min(280, 2.6 * width):
            continue
        if min(hi, segment_depth.max()) - max(lo, segment_depth.min()) < min(65, .28 * (hi - lo)):
            continue
        sides[int(offset > 0)].append((abs(offset), seg))
    if not all(sides):
        rejected["iki yan kenar bulunamadı"] += 1
        return
    track_lines = np.array([_line(t[[0, -1], 1:3]) for t in traces])
    centers = np.array([np.mean(t[:, 1:3], axis=0) for t in traces])
    for _, left in sorted(sides[0], key=lambda s: s[0])[:4]:
        for _, right in sorted(sides[1], key=lambda s: s[0])[:4]:
            a, b = _line(left), _line(right)
            vp = np.cross(a, b)
            errors = _vp_error(vp, track_lines, centers)
            if errors[0] > .10 or np.mean(errors < .14) < .45:
                rejected["kaçış noktası uyumsuz"] += 1
                continue
            # Prefer seams supported across the corridor. They may lie inside a
            # long trajectory or slightly beyond its observed endpoints.
            spans = [(z, seg) for z, seg in transverse if lo - .4 * (hi-lo) <= z <= hi + .4 * (hi-lo)
                     and _spans_corridor(seg, a, b)]
            pairs = []
            for (z1, s1), (z2, s2) in combinations(sorted(spans, key=lambda p: p[0]), 2):
                if z2 - z1 < max(32, .25 * (hi-lo)) or abs(_line(s1)[:2] @ _line(s2)[:2]) <= .94:
                    continue
                pairs.append((abs(z1-lo) + abs(z2-hi), s1, s2))
            sections = []
            for _, first, last in sorted(pairs, key=lambda pair: pair[0])[:3]:
                sections.append((_line(first), _line(last), [first, last]))
            if not sections:
                single = []
                if abs(axis[0]) > .5 and not spans:
                    rejected["eğik geçişte enine destek yok"] += 1
                    continue
                normal = axis if hint is None else hint
                if spans:
                    single = [min(spans, key=lambda p: min(abs(p[0]-lo), abs(p[0]-hi)))[1]]
                    normal = _line(single[0])[:2]
                front, back = [np.r_[normal, -normal @ (center + axis * z)] for z in (lo, hi)]
                sections.append((front, back, single))
            for front, back, ends in sections:
                measured = len(ends) == 2
                corners = [_intersect(x, y) for x, y in ((a, front), (b, front), (b, back), (a, back))]
                if any(p is None for p in corners):
                    rejected["paralel kesit"] += 1
                    continue
                quad = np.array(corners)
                if np.any(quad < 0) or np.any(quad >= size):
                    rejected["görüntü dışı"] += 1
                    continue
                far, near = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])
                if min(far, near) < 26 or not .20 < far / near < 1.18:
                    rejected["perspektif oranı"] += 1
                    continue
                if cv2.contourArea(quad.astype(np.float32)) < .006 * np.prod(size):
                    rejected["küçük alan"] += 1
                    continue
                try:
                    transform = ViewTransformer(quad, 1., 1.)
                except CalibrationError:
                    rejected["geçersiz homografi"] += 1
                    continue
                runs = []
                for t, err in zip(traces, errors):
                    if err > .14:
                        continue
                    projected = cv2.perspectiveTransform(t[:, None, 1:3].copy(), transform.matrix)[:, 0]
                    run = _longest_run(np.all((projected >= 0) & (projected <= 1), axis=1))
                    if run >= 5:
                        runs.append(run)
                    elif t is track:
                        break
                if not runs or max(runs) < 10:
                    rejected["kısa geçiş"] += 1
                    continue
                used = [left, right, *ends]
                vps = [vp] + ([np.cross(front, back)] if measured else [])
                yield quad, used, runs, vps, errors[0], measured


def _sensitivity(quad, scale):
    """Worst relative length drift on interior probes under single-axis ±2 px changes."""
    plane = np.array([[[.2, .2], [.8, .2], [.8, .8], [.2, .8]]], np.float32)
    probes = cv2.perspectiveTransform(plane, np.linalg.inv(ViewTransformer(quad, 1., 1.).matrix))
    worst = 0.
    for axis in np.eye(8).reshape(8, 4, 2):
        for sign in (-1, 1):
            try:
                h = ViewTransformer(quad + sign * 2 * scale * axis, 1., 1.).matrix
            except CalibrationError:
                return np.inf
            p = cv2.perspectiveTransform(probes, h)[0]
            lengths = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
            if not np.isfinite(lengths).all():
                return np.inf
            worst = max(worst, float(np.max(abs(lengths / .6 - 1))))
    return worst


def _propose(traces, segments, size, scale, frames, fps, evidence=None):
    rejected = Counter()
    candidates = []
    motion_vp = _motion_vp(traces)
    hint = _scene_normal(segments, size, motion_vp)
    # Consider both traffic directions and avoid giving all seeds to one flow.
    seeds = []
    for sign in (-1, 1):
        group = [t for t in traces if (t[-1, 2] - t[0, 2] or t[-1, 1] - t[0, 1]) * sign > 0]
        seeds.extend(group[:10])
    for t in seeds:
        flow = t[-1, 1:3] - t[0, 1:3]
        ordered = [t] + [u for u in traces if u is not t and
                         (u[-1, 1:3] - u[0, 1:3]) @ flow > 0]
        for quad, lines, runs, vps, residual, measured in _candidate(
                t, segments, ordered, size, motion_vp, rejected, hint):
            support = [evidence[id(line)] for line in lines] if evidence else [(1., ())] * len(lines)
            temporal = min(s[0] for s in support)
            sides = min(np.linalg.norm(s[0] - s[1]) / np.linalg.norm(quad[i] - quad[3-i])
                        for i, s in enumerate(lines[:2]))
            if sides < .4:
                rejected["kısa yan destek"] += 1
                continue
            fit = 1 - residual / .14
            score = (2 * measured + fit + temporal + min(1., sides)
                     + min(len(runs), 4) / 4 + min(np.median(runs) / 40, 1.))
            candidates.append((score, quad, lines, runs, vps, residual, measured, support))
    ranked = []
    for base, quad, lines, runs, vps, residual, measured, support in sorted(
            candidates, key=lambda c: -c[0]):
        if any(np.max(np.linalg.norm(quad - item[1], axis=1)) < 12 for item in ranked):
            rejected["benzer aday"] += 1
            continue
        drift = _sensitivity(quad, scale)
        if drift > .10:
            rejected["piksel hassasiyeti"] += 1
            continue
        score = float(base - 10 * drift)
        original = tuple(map(tuple, (quad / scale).tolist()))
        edges = tuple(tuple(map(tuple, (s / scale).tolist())) for s in lines)
        meta = dict(points=original, lines=edges, dwell=tuple(runs), cross=measured,
                    residual=float(residual), drift=drift, support=support, score=score)
        ranked.append((score, quad, meta, vps))
        if len(ranked) >= 24:
            break
    ranked.sort(key=lambda c: -c[0])
    stats = dict(frames=frames, fps=fps, alternatives=tuple(r[2] for r in ranked[:3]),
                 rejected=tuple(rejected.most_common()), trace_count=len(traces), edge_count=len(segments))
    if not ranked:
        why = rejected.most_common(1)[0][0] if rejected else "yetersiz hareket"
        return CalibrationSuggestion(reason=f"{len(traces)} iz, {len(segments)} kalıcı çizgi · {why}.", **stats)
    _, _, best, vps = ranked[0]
    runs = best["dwell"]
    original = best["points"]
    ViewTransformer(original, 1., 1.)
    confidence = "Düşük"
    if best["cross"] and best["drift"] < .07:
        confidence = "Yüksek" if (len(runs) >= 3 and min(runs) >= 15 and best["residual"] < .05
                                  and best["drift"] < .03) else "Orta"
    detail = "iki enine çizgi" if best["cross"] else "enine sınırlar yaklaşık"
    if best["drift"] >= .07:
        detail += ", piksel değişimine hassas"
    reason = f"{len(runs)} iz, iki kalıcı yan kenar, {detail}. Fiziksel dikliği kontrol edin."
    points = tuple(tuple((p / [scale[0], scale[1], 1]).tolist()) for p in vps)
    return CalibrationSuggestion(original, confidence, reason, len(runs), best["lines"], runs, points, **stats)


def load_inference(factory):
    """Retry only device initialization, before any observations are consumed."""
    import torch
    import logging
    try:
        if torch.cuda.is_available():
            torch.cuda.init()
            return factory("cuda")
    except Exception as error:
        cause = str(error).lower()
        if not any(k in cause for k in ("cuda", "cudnn", "nvidia", "out of memory")):
            raise
        logging.getLogger(__name__).warning("GPU başlatılamadı, CPU kullanılacak: %s", error)
    return factory("cpu")


def _new_tracker(weights):
    if not Path(weights).is_file():
        raise FileNotFoundError("Yerel araç modeli bulunamadı.")
    return VehicleTracker(trail_length=0, detector=load_inference(lambda device: VehicleDetector(str(Path(weights).resolve()), device=device)))


def suggest_calibration(path, weights, *, should_stop, progress=lambda done, total: None,
                        reader_factory=VideoReader, tracker_factory=_new_tracker, scale_callback=None):
    """Read short consecutive windows. Never carry ByteTrack state over a seek."""
    if should_stop():
        return None
    with reader_factory(path) as reader:
        fps = reader.fps
        size = np.array([reader.width, reader.height])
        if min(size) < 64 or max(size) > 12 * min(size) or not np.isfinite(fps) or fps <= 0:
            return CalibrationSuggestion(reason="Video boyutu veya kare hızı geçersiz.")
        scaled = np.rint(size * DIAGONAL / np.linalg.norm(size)).astype(int)
        scale = scaled / size
        box_scale = np.tile(scale, 2)
        length = min(MAX_FRAMES, max(30, round(3 * fps)))
        count = max(0, reader.frame_count)
        if 20 <= count < 2 * length:
            length = count // 2
        windows = min(MAX_WINDOWS, max(1, count // length))
        starts = np.linspace(0, max(0, count - length), windows, dtype=int)
        budget = min(count or length, length * windows)
        traces, windows_seen = [], []
        backgrounds = []
        frames = 0
        first = None
        proposal = CalibrationSuggestion(reason="Video okunamadı.")
        shared_tracker = tracker_factory(weights) if tracker_factory is _new_tracker else None  # Create a shared tracker instance if the tracker_factory is the default one
        for win_idx, start in enumerate(starts):
            if should_stop():
                return None
            if shared_tracker is not None:  #Added to reset the shared tracker for each window to avoid state carryover
                if win_idx > 0:
                    shared_tracker.reset()
                tracker = shared_tracker
            else:
                tracker = tracker_factory(weights)
            history, samples = {}, []
            for idx, frame in reader.read_frames(start_frame=int(start), max_frames=length):
                if should_stop():
                    return None
                if frame.shape[:2] != tuple(size[::-1]):
                    return CalibrationSuggestion(reason="Görüntü boyutu değişti.", frames=frames, fps=fps)
                vehicles = tracker.track(frame)
                if should_stop():
                    return None
                frames += 1
                progress(frames, budget)
                sample = (idx - start) % max(1, length // 6) == 0
                if sample:
                    small = cv2.resize(frame, tuple(scaled), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if scale_callback:
                        backgrounds.append(gray)
                    mask = np.full_like(gray, 255)
                for obj in vehicles:
                    x1, y1, x2, y2 = np.array(obj.bbox) * box_scale
                    if sample:
                        pad = max(5, int(.10 * max(x2-x1, y2-y1)))
                        cv2.rectangle(mask, (int(x1)-pad, int(y1)-pad), (int(x2)+pad, int(y2)+pad), 0, -1)
                    if min(x1, y1, scaled[0]-x2, scaled[1]-y2) < 2 or x2-x1 < 10:
                        continue
                    history.setdefault(obj.track_id, []).append(
                        (idx, *(obj.bottom_center * scale), obj.confidence, x2 - x1))
                if sample:
                    if first is None:
                        first, first_mask = gray, mask.copy()
                    else:
                        reason = _static(first, gray, mask & first_mask)
                        if reason:
                            return CalibrationSuggestion(reason=reason, frames=frames, fps=fps)
                    # Ignore saturated graphics and signs for edge extraction.
                    chroma = np.ptp(small, axis=2)
                    mask[cv2.dilate(chroma, np.ones((5, 5), np.uint8)) > 65] = 0
                    samples.append(_edge_sample(gray, mask))
            if shared_tracker is None:  #added this to ensure that the tracker is deleted only if it was created in this function
                del tracker
            if should_stop():
                return None
            traces.extend(_tracks(history))
            if not samples:
                continue
            windows_seen.append(_window(samples))
            if len(windows_seen) < 2:
                proposal = CalibrationSuggestion(reason="İki ayrı zaman penceresi gerekli.", frames=frames, fps=fps)
                continue
            segments, evidence = _persistent(windows_seen)
            proposal = _propose(_distinct(traces), segments, scaled, scale, frames, fps, evidence=evidence)
            if proposal.confidence in ("Orta", "Yüksek") and proposal.tracks >= 3:
                break
        if scale_callback and proposal.points and not should_stop():
            proposal = scale_callback(proposal, size, backgrounds)
            if not should_stop():
                proposal = recommend_area(proposal, _distinct(traces), scale, size)
        return None if should_stop() else proposal


def recommend_area(proposal, traces, scale, size):
    # Evaluate only within observed road boundaries. Retain the full patch on ties.
    from dataclasses import replace
    view = ViewTransformer(proposal.points, 1, 1)
    samples = []
    for track in traces:
        xy = track[:, 1:3]/scale
        uv = np.array(view.transform_points(xy))
        if abs(uv[-1, 0]-uv[0, 0]) > .4*abs(uv[-1, 1]-uv[0, 1]):
            continue
        border = np.minimum(xy, size-xy).min(axis=1)
        quality = track[:, 3]*np.minimum(1, track[:, 4]/32)*np.minimum(1, border/25)
        samples.append((uv, quality))
    inverse = np.linalg.inv(view.matrix)

    def evaluate(bounds):
        x, y, right, bottom = bounds
        corners = np.float32([[x,y], [right,y], [right,bottom], [x,bottom]])
        pixels = cv2.perspectiveTransform(corners[None], inverse)[0]
        sensitivity = float(max(np.linalg.norm(np.array(view.transform_points(pixels+delta))-corners,
                                               axis=1).max() for delta in ((1,0),(0,1))))
        runs, score = [], 0.
        for uv, quality in samples:
            ids = np.flatnonzero(((uv >= [x,y]) & (uv <= [right,bottom])).all(axis=1))
            if len(ids) < 5:
                continue
            run = max(np.split(ids, np.where(np.diff(ids)>1)[0]+1), key=len)
            if len(run) >= 5:
                runs.append(len(run))
                score += (len(run)-4)*quality[run].mean()
        return (float(score/(1+30*sensitivity)), len(runs), sum(runs), max(runs, default=0), sensitivity)

    full = (0., 0., 1., 1.)
    base = evaluate(full)
    best, chosen = base, full
    for trim in (.05, .1, .2):
        for bounds in ((0,trim,1,1), (0,0,1,1-trim), (trim,0,1-trim,1)):
            value = evaluate(bounds)
            if value[1] >= base[1] and value[0] > max(best[0], base[0]*1.03):
                best, chosen = value, bounds
    return replace(proposal, optimal=chosen, metrics=(base, best))
