"""Short plate-only continuity window; speed state keeps its own lifetime."""

import math


class PlateHistory:
    def __init__(self, grace_frames: int):
        self.grace_frames = grace_frames
        self.seen: dict[int, tuple[int, tuple]] = {}

    def expire(self, frame: int, active_ids=()) -> list[int]:
        expired = [tid for tid, (last, _) in self.seen.items()
                   if tid not in active_ids and frame - last > self.grace_frames]
        for tid in expired:
            del self.seen[tid]
        return expired

    def observe(self, track_id: int, bbox: tuple, frame: int) -> bool:
        previous = self.seen.get(track_id)
        self.seen[track_id] = (frame, bbox)
        if previous is None:
            return False
        last, old = previous
        if frame <= last or frame - last > self.grace_frames + 1:
            return True
        if not all(math.isfinite(v) for v in (*old, *bbox)):
            return True
        x1, y1, x2, y2 = bbox
        a1, b1, a2, b2 = old
        area = max(0, x2 - x1) * max(0, y2 - y1)
        old_area = max(0, a2 - a1) * max(0, b2 - b1)
        if not area or not old_area or not .25 <= area / old_area <= 4:
            return True
        distance = math.hypot((x1 + x2 - a1 - a2) / 2, (y1 + y2 - b1 - b2) / 2)
        diagonal = max(math.hypot(x2 - x1, y2 - y1), math.hypot(a2 - a1, b2 - b1))
        return distance > diagonal * .5
