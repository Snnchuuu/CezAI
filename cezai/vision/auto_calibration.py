"""Bounded, geometry-only road proposals. No physical scale or speed inference."""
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


def _segments(gray, mask):
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 35, 105)
    # Dense texture (foliage, fencing) can otherwise dominate the Hough accumulator.
    edges[(mask == 0) | (cv2.blur(edges, (15, 15)) > 52)] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 28, minLineLength=42, maxLineGap=10)
    if lines is None:
        return []
    # A broken text baseline is not a seam. Require actual edge pixels along the line.
    support = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    segments = sorted(lines.reshape(-1, 2, 2).astype(float),
                      key=lambda x: -np.linalg.norm(x[1] - x[0]))[:160]
    if not segments:
        return []
    a, b = np.stack(segments).transpose(1, 0, 2)
    x, y = np.rint(np.linspace(a, b, 64)).astype(int).transpose(2, 0, 1)
    return [s for s, ratio in zip(segments, (support[y, x] > 0).mean(axis=0)) if ratio >= .82][:100]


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


def _persistent(samples):
    """Require the same edge in at least two distinct masked frames."""
    result = []
    if len(samples) < 2:
        return result
    indexed = [(i, s) for i, batch in enumerate(samples) for s in batch]
    if not indexed:
        return result
    ids, segs = zip(*sorted(indexed, key=lambda t: -np.linalg.norm(t[1][1] - t[1][0])))
    lines = np.array([_line(s) for s in segs])
    centers = np.mean(segs, axis=1)
    covered = np.zeros(len(ids), bool)
    for i, (s, line) in enumerate(zip(segs, lines)):
        if covered[i]:
            continue
        near = ((abs(lines[:, :2] @ line[:2]) > .9994)
                & (abs(centers @ line[:2] + line[2]) < 5)
                & (np.linalg.norm(centers - centers[i], axis=1) < np.linalg.norm(s[1] - s[0])))
        if np.any(near & (np.asarray(ids) != ids[i])):
            result.append(s)
            covered |= near
        if len(result) >= 140:
            break
    return result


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


def _candidate(track, segments, traces, size, motion_vp):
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
        return
    for seg in segments:
        line = _line(seg)
        segment_depth = (seg - center) @ axis
        if abs(line[:2] @ axis) > .78:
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
        if min(hi, segment_depth.max()) - max(lo, segment_depth.min()) < .28 * (hi - lo):
            continue
        sides[int(offset > 0)].append((abs(offset), seg))
    if not any(sides):
        return
    inferred = not all(sides)
    if inferred:
        if motion_vp is None:
            return
        # One occluded side: mirror the supported edge about the trace at its
        # midpoint, then project toward the independent motion vanishing point.
        missing = int(not sides[1])
        offset = min(item[0] for item in sides[1 - missing])
        if not .45 * width <= offset <= 1.65 * width:
            return
        start = center + (2 * missing - 1) * offset * across
        ray = motion_vp[:2] - start * motion_vp[2]
        if np.linalg.norm(ray) < 1e-6:
            return
        sides[missing].append((offset, np.array([start, start + ray])))
        sides[1 - missing] = [min(sides[1 - missing], key=lambda pair: pair[0])]
    track_lines = np.array([_line(t[[0, -1], 1:3]) for t in traces])
    centers = np.array([np.mean(t[:, 1:3], axis=0) for t in traces])
    for _, left in sorted(sides[0], key=lambda s: s[0])[:4]:
        for _, right in sorted(sides[1], key=lambda s: s[0])[:4]:
            a, b = _line(left), _line(right)
            vp = np.cross(a, b)
            errors = _vp_error(vp, track_lines, centers)
            if errors[0] > .12 or np.mean(errors < .14) < .45:
                continue
            # Prefer observed cross seams. Otherwise use local normals only as a rough draft.
            ends = []
            for target in (lo, hi):
                choices = [(abs(z - target), seg) for z, seg in transverse
                           if abs(z - target) < .19 * (hi - lo) and _spans_corridor(seg, a, b)]
                ends.append(min(choices, key=lambda c: c[0])[1] if choices else None)
            measured = all(s is not None for s in ends)
            if measured:
                front, back = map(_line, ends)
                measured = abs(front[:2] @ back[:2]) > .94
            if not measured:
                # Never promote a single seam to an observed transverse VP.
                normal = axis
                single = [seg for seg in ends if seg is not None]
                if len(single) == 1:
                    normal = _line(single[0])[:2]
                front, back = [np.r_[normal, -normal @ (center + axis * z)] for z in (lo, hi)]
            corners = [_intersect(x, y) for x, y in ((a, front), (b, front), (b, back), (a, back))]
            if any(p is None for p in corners):
                continue
            quad = np.array(corners)
            if np.any(quad < 0) or np.any(quad >= size):
                continue
            far, near = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])
            if min(far, near) < 26 or not .20 < far / near < 1.18:
                continue
            if cv2.contourArea(quad.astype(np.float32)) < .006 * np.prod(size):
                continue
            try:
                transform = ViewTransformer(quad, 1., 1.)
            except CalibrationError:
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
                continue
            if inferred and len(runs) < 2:
                continue
            used = ([right if missing == 0 else left] if inferred else [left, right])
            if measured:
                used.extend(ends)
            elif len(single) == 1:
                used.extend(single)
            vps = [vp] + ([np.cross(front, back)] if measured else [])
            score = (not inferred, measured, len(runs), min(30, max(runs)), -errors[0], -abs(near - 1.6 * width))
            yield score, quad, used, runs, vps


def _propose(traces, segments, size, scale, frames, fps):
    best = None
    motion_vp = _motion_vp(traces)
    for t in traces[:16]:
        ordered = [t] + [other for other in traces if other is not t]
        for candidate in _candidate(t, segments, ordered, size, motion_vp):
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        reason = ("Güvenilir hareket izi yok." if not traces else
                  f"{len(traces)} iz ve {len(segments)} kalıcı çizgi ile tutarlı koridor bulunamadı.")
        return CalibrationSuggestion(reason=reason, frames=frames, fps=fps)
    score, quad, lines, runs, vps = best
    original = tuple(map(tuple, (quad / scale).tolist()))
    ViewTransformer(original, 1., 1.)  # Non-metric unit rectangle for validation only.
    confidence = "Düşük"
    if score[0] and score[1]:
        confidence = "Yüksek" if len(runs) >= 3 and min(runs) >= 15 and -score[4] < .05 else "Orta"
    detail = "iki enine çizgi" if score[1] else "enine sınırlar yaklaşık, kontrol edin"
    sides = "iki yan kenar" if score[0] else "bir yan kenar tahmini"
    reason = f"{len(runs)} iz, {sides}, {detail}. En uzun geçiş {max(runs)} kare."
    edges = tuple(tuple(map(tuple, (s / scale).tolist())) for s in lines)
    # Convert homogeneous VP coordinates to original pixels, keeping infinity representable.
    points = tuple(tuple((p / [scale[0], scale[1], 1]).tolist()) for p in vps)
    return CalibrationSuggestion(original, confidence, reason, len(runs), edges, tuple(runs),
                                 points, frames, fps)


def _new_tracker(weights):
    if not Path(weights).is_file():
        raise FileNotFoundError("Yerel araç modeli bulunamadı.")
    return VehicleTracker(detector=VehicleDetector(str(Path(weights).resolve())))


def suggest_calibration(path, weights, *, should_stop, progress=lambda done, total: None,
                        reader_factory=VideoReader, tracker_factory=_new_tracker):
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
        length = min(MAX_FRAMES, max(30, round(3 * fps)))
        count = max(0, reader.frame_count)
        windows = min(MAX_WINDOWS, max(1, count // length))
        starts = np.linspace(0, max(0, count - length), windows, dtype=int)
        budget = min(count or length, length * windows)
        traces, samples = [], []
        frames = 0
        first = None
        proposal = CalibrationSuggestion(reason="Video okunamadı.")
        for start in starts:
            if should_stop():
                return None
            tracker = tracker_factory(weights)
            history = {}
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
                    mask = np.full_like(gray, 255)
                for obj in vehicles:
                    x1, y1, x2, y2 = np.array(obj.bbox) * np.tile(scale, 2)
                    if sample:
                        cv2.rectangle(mask, (int(x1)-5, int(y1)-5), (int(x2)+5, int(y2)+5), 0, -1)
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
                    samples.append(_segments(gray, mask))
            del tracker
            if should_stop():
                return None
            traces.extend(_tracks(history))
            traces.sort(key=lambda t: -len(t))
            proposal = _propose(traces, _persistent(samples), scaled, scale, frames, fps)
            if proposal.confidence in ("Orta", "Yüksek") and proposal.tracks >= 3:
                break
        return None if should_stop() else proposal
