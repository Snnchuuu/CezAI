"""Configurable project penalty rules, independent of persistence and UI.

Percentages use percentage points: 10 means ten percent, not 0.10.
The caller explicitly chooses all thresholds and their boundary semantics.
"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
import math


def _number(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} is outside the supported numeric range.") from None
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}.")
    return result


@dataclass(frozen=True)
class PenaltyTier:
    min_excess_percentage: float
    fine_amount: float
    penalty_points: int
    lower_bound_inclusive: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_excess_percentage", _number(
            self.min_excess_percentage, "min_excess_percentage", positive=True,
        ))
        object.__setattr__(self, "fine_amount", _number(self.fine_amount, "fine_amount"))
        if isinstance(self.penalty_points, bool) or not isinstance(self.penalty_points, int):
            raise TypeError("penalty_points must be an integer.")
        if self.penalty_points < 0:
            raise ValueError("penalty_points must be non-negative.")
        if not isinstance(self.lower_bound_inclusive, bool):
            raise TypeError("lower_bound_inclusive must be a boolean.")


@dataclass(frozen=True)
class PenaltyResult:
    fine_amount: float
    penalty_points: int
    tier: int | None
    excess_percentage: float

    @property
    def is_penalizable(self) -> bool:
        """A matched tier is penalizable even if its configured fine is zero."""
        return self.tier is not None


@dataclass(frozen=True)
class PenaltyPolicy:
    """Ordered, immutable tiers; the last tier has no upper bound.

    At a shared boundary the next tier's inclusion flag determines ownership.
    Replace the whole policy to apply an admin settings update atomically.
    """

    tiers: tuple[PenaltyTier, ...]

    def __post_init__(self) -> None:
        tiers = tuple(self.tiers)
        if not tiers:
            raise ValueError("At least one penalty tier is required.")
        if any(not isinstance(tier, PenaltyTier) for tier in tiers):
            raise TypeError("tiers must contain PenaltyTier instances.")
        if any(a.min_excess_percentage >= b.min_excess_percentage
               for a, b in zip(tiers, tiers[1:])):
            raise ValueError("Tier thresholds must be strictly increasing.")
        object.__setattr__(self, "tiers", tiers)

    def evaluate(self, speed: float, speed_limit: float) -> PenaltyResult:
        speed = _number(speed, "speed")
        speed_limit = _number(speed_limit, "speed_limit", positive=True)
        # Decimal text conversion avoids binary division artifacts at boundaries.
        # Cross multiplication selects tiers without rounding the percentage.
        with localcontext() as context:
            context.prec = 50
            limit = Decimal(str(speed_limit))
            excess = max(Decimal(0), Decimal(str(speed)) - limit) * 100
            percentage = float(excess / limit)
            if not math.isfinite(percentage):
                raise ValueError("Computed excess percentage is outside the supported range.")
            for index in range(len(self.tiers) - 1, -1, -1):
                tier = self.tiers[index]
                boundary = limit * Decimal(str(tier.min_excess_percentage))
                if excess > boundary or (tier.lower_bound_inclusive and excess == boundary):
                    return PenaltyResult(
                        tier.fine_amount, tier.penalty_points, index + 1, percentage,
                    )
        return PenaltyResult(0.0, 0, None, percentage)


def project_highway_policy() -> PenaltyPolicy:
    """Project tariff, NOT a current legal tariff.

    Amounts/points: README.md lines 70-72. Document endpoint ambiguity was
    resolved by the project owner: [10, 30), [30, 50), [50, infinity).
    """
    return PenaltyPolicy((
        PenaltyTier(10, 1506, 10, True),
        PenaltyTier(30, 3135, 15, True),
        PenaltyTier(50, 6439, 20, True),
    ))
