"""Bounded sampling of improving plate crops, independent of OCR/model APIs."""

from dataclasses import dataclass


@dataclass
class PlateReadSchedule:
    probes: int = 0
    reads: int = 0
    recovery_reads: int = 0
    last_probe: int | None = None
    last_read: int | None = None
    probe_area: int = 0
    quality_area: int = 0
    quality_reads: int = 0
    small_reads: int = 0
    last_detection_found: bool | None = None
    last_probe_early: bool = False

    def probe_due(self, frame: int, area: int, interval: int, budget: int,
                  early_departing: bool = False, pending_confirmation: bool = False) -> bool:
        self.last_probe_early = False
        if self.probes >= budget * 4:
            return False
        if self.last_probe is not None:
            elapsed = frame - self.last_probe
            # FIX-PLATE-06: optional bounded early retry for a shrinking vehicle.
            # One missing initial detection or one pending vote may use it.
            self.last_probe_early = bool(early_departing and area <= self.probe_area * .97
                and elapsed >= interval and ((self.probes == 1 and self.last_detection_found is False)
                    or (self.quality_reads == 1 and pending_confirmation)))
            if not self.last_probe_early and elapsed < interval * 3:
                return False
            # Sparse stationary probes preserve the budget while traffic waits.
            # Once OCR-sized plates appear, revisit sooner: the vehicle box can
            # shrink at the image edge while its plate is still approaching.
            revisit = interval * (6 if self.reads else 18)
            if not self.last_probe_early and area < self.probe_area * 1.15 and elapsed < revisit:
                return False
        self.probes += 1
        self.last_probe, self.probe_area = frame, area
        return True

    def ocr_due(self, frame: int, width: int, height: int, interval: int, budget: int,
                small_budget: int = 0, early_confirmation: bool = False) -> bool:
        # The default quality band preserves the optimized baseline; it is a
        # sampling limit, never a guarantee that smaller plates are unreadable.
        small = width < 56 or height < 14
        # FIX-PLATE-05: opt-in small crops share the existing total OCR budget.
        if small and (width < 48 or height < 10 or self.small_reads >= small_budget):
            return False
        if self.last_read is not None and frame - self.last_read < interval:
            return False
        area = width * height
        improved = area >= self.quality_area * 1.25
        if self.reads >= budget:
            if self.recovery_reads >= 2 or area < self.quality_area * 1.5:
                return False
            self.recovery_reads += 1
        else:
            if improved:
                self.quality_reads = 0
            if self.quality_reads >= 2:
                return False
            if (not improved and self.last_read is not None and frame - self.last_read < interval * 6
                    and not (early_confirmation and self.quality_reads == 1)):
                return False
        if improved:
            self.quality_area = area
        self.quality_reads += 1
        self.reads += 1
        self.small_reads += int(small)
        self.last_read = frame
        return True
