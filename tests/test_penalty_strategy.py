from dataclasses import FrozenInstanceError
import math

import pytest

from cezai.core.interfaces import IPenaltyStrategy
from cezai.core.observers import ViolationEvent
from cezai.core.vehicles import Car
from cezai.penalty import (
    HighwayPenaltyStrategy, PenaltyPolicy, PenaltyResult, PenaltyTier,
    project_highway_policy,
)


@pytest.mark.parametrize("speed,fine,points,tier", [
    (0, 0, 0, None), (90, 0, 0, None), (100, 0, 0, None),
    (105, 0, 0, None), (109.999999, 0, 0, None),
    (110, 1506, 10, 1), (110.000001, 1506, 10, 1),
    (129.999999, 1506, 10, 1), (130, 3135, 15, 2),
    (130.000001, 3135, 15, 2), (149.999999, 3135, 15, 2),
    (150, 6439, 20, 3), (150.000001, 6439, 20, 3), (500, 6439, 20, 3),
])
def test_project_tariff(speed, fine, points, tier):
    strategy = HighwayPenaltyStrategy()
    result = strategy.calculate_details(speed, 100)
    assert isinstance(strategy, IPenaltyStrategy)
    assert isinstance(result, PenaltyResult)
    assert result.fine_amount == fine
    assert result.penalty_points == points
    assert result.tier == tier
    assert result.is_penalizable is (tier is not None)
    assert result.excess_percentage == pytest.approx(max(0, speed - 100))
    assert strategy.calculate_penalty(speed, 100) == float(fine)
    assert type(strategy.calculate_penalty(speed, 100)) is float


@pytest.mark.parametrize("limit,boundary,below,at", [
    (100, 110, 0, 1506), (100, 130, 1506, 3135), (100, 150, 3135, 6439),
    (90, 99, 0, 1506), (90, 117, 1506, 3135), (90, 135, 3135, 6439),
    (0.1, 0.11, 0, 1506), (0.1, 0.13, 1506, 3135), (0.1, 0.15, 3135, 6439),
])
def test_adjacent_representable_floats_at_boundaries(limit, boundary, below, at):
    strategy = HighwayPenaltyStrategy()
    assert strategy.calculate_penalty(math.nextafter(boundary, -math.inf), limit) == below
    assert strategy.calculate_penalty(boundary, limit) == at
    assert strategy.calculate_penalty(math.nextafter(boundary, math.inf), limit) == at


def test_speeding_is_not_the_same_as_penalizable():
    car = Car(1, speed_limit=100, speed=105)
    assert car.is_speeding()
    assert not HighwayPenaltyStrategy().calculate_details(car.speed, car.get_speed_limit()).is_penalizable


@pytest.mark.parametrize("field,value,error", [
    ("speed", -1, ValueError), ("speed", float("nan"), ValueError),
    ("speed", float("inf"), ValueError), ("speed", float("-inf"), ValueError),
    ("speed", True, TypeError), ("speed", "110", TypeError), ("speed", None, TypeError),
    ("speed_limit", 0, ValueError), ("speed_limit", -1, ValueError),
    ("speed_limit", float("nan"), ValueError), ("speed_limit", float("inf"), ValueError),
    ("speed_limit", float("-inf"), ValueError), ("speed_limit", False, TypeError),
    ("speed_limit", "100", TypeError), ("speed_limit", None, TypeError),
    ("speed", 10 ** 400, ValueError),
])
def test_invalid_measurements(field, value, error):
    kwargs = {"speed": 110, "speed_limit": 100, field: value}
    strategy = HighwayPenaltyStrategy()
    with pytest.raises(error):
        strategy.calculate_penalty(**kwargs)
    with pytest.raises(error):
        strategy.calculate_details(**kwargs)
    with pytest.raises(error):
        strategy.policy.evaluate(**kwargs)


def test_finite_inputs_with_unrepresentable_percentage_are_rejected():
    with pytest.raises(ValueError, match="Computed excess percentage"):
        HighwayPenaltyStrategy().calculate_details(1e308, 5e-324)


@pytest.mark.parametrize("kwargs,error", [
    ({"min_excess_percentage": 0}, ValueError),
    ({"min_excess_percentage": -1}, ValueError),
    ({"min_excess_percentage": float("nan")}, ValueError),
    ({"min_excess_percentage": float("inf")}, ValueError),
    ({"min_excess_percentage": True}, TypeError),
    ({"fine_amount": -1}, ValueError), ({"fine_amount": float("inf")}, ValueError),
    ({"fine_amount": float("nan")}, ValueError), ({"fine_amount": "1506"}, TypeError),
    ({"fine_amount": False}, TypeError),
    ({"penalty_points": -1}, ValueError), ({"penalty_points": 1.5}, TypeError),
    ({"penalty_points": True}, TypeError), ({"penalty_points": "10"}, TypeError),
    ({"lower_bound_inclusive": 1}, TypeError),
])
def test_invalid_tier_configuration(kwargs, error):
    values = dict(min_excess_percentage=10, fine_amount=1506,
                  penalty_points=10, lower_bound_inclusive=True)
    values.update(kwargs)
    with pytest.raises(error):
        PenaltyTier(**values)


@pytest.mark.parametrize("thresholds", [(10, 10), (30, 10)])
def test_duplicate_or_unordered_thresholds_are_rejected(thresholds):
    with pytest.raises(ValueError, match="strictly increasing"):
        PenaltyPolicy(tuple(PenaltyTier(t, 100, 1, True) for t in thresholds))


def test_empty_or_invalid_tiers_are_rejected():
    with pytest.raises(ValueError):
        PenaltyPolicy(())
    with pytest.raises(TypeError):
        PenaltyPolicy(("invalid",))


def test_runtime_reconfiguration_changes_thresholds_amounts_points_and_tier_count():
    strategy = HighwayPenaltyStrategy()
    other = HighwayPenaltyStrategy()
    before = strategy.calculate_details(110, 100)
    strategy.policy = PenaltyPolicy((
        PenaltyTier(5, 2000.75, 3, True),
        PenaltyTier(20, 4000.50, 7, True),
    ))
    result = strategy.calculate_details(110, 100)
    assert result.fine_amount == 2000.75
    assert result.penalty_points == 3
    assert result.tier == 1
    assert strategy.calculate_details(120, 100).tier == 2
    assert strategy.calculate_penalty(120, 100) == 4000.50
    assert strategy.calculate_penalty(104, 100) == 0
    assert other.calculate_penalty(110, 100) == 1506
    assert before.fine_amount == 1506


def test_exclusive_lower_bounds_can_be_configured():
    strategy = HighwayPenaltyStrategy(PenaltyPolicy((
        PenaltyTier(10, 100, 1, False), PenaltyTier(30, 200, 2, False),
    )))
    assert strategy.calculate_penalty(110, 100) == 0
    assert strategy.calculate_penalty(math.nextafter(110, math.inf), 100) == 100
    assert strategy.calculate_penalty(130, 100) == 100
    assert strategy.calculate_penalty(math.nextafter(130, math.inf), 100) == 200


def test_zero_fine_is_still_a_matched_tier():
    strategy = HighwayPenaltyStrategy(PenaltyPolicy((PenaltyTier(10, 0, 0, True),)))
    assert strategy.calculate_details(110, 100).is_penalizable


def test_policy_copies_input_and_rules_and_results_are_immutable():
    source = [PenaltyTier(10, 100, 1, True)]
    policy = PenaltyPolicy(source)
    source.clear()
    assert len(policy.tiers) == 1
    with pytest.raises(FrozenInstanceError):
        policy.tiers = ()
    with pytest.raises(FrozenInstanceError):
        policy.tiers[0].fine_amount = 999
    with pytest.raises(FrozenInstanceError):
        policy.evaluate(110, 100).fine_amount = 999


@pytest.mark.parametrize("value", [None, {}, "policy", 42])
def test_invalid_policy_update_preserves_previous_policy(value):
    strategy = HighwayPenaltyStrategy()
    previous = strategy.policy
    with pytest.raises(TypeError):
        strategy.policy = value
    assert strategy.policy is previous


def test_invalid_policy_constructor():
    with pytest.raises(TypeError):
        HighwayPenaltyStrategy("invalid")


def test_float_contract_supports_interchangeable_strategies():
    class FixedPenaltyStrategy(IPenaltyStrategy):
        def calculate_penalty(self, speed: float, speed_limit: float) -> float:
            return 42.0

    def use_strategy(strategy: IPenaltyStrategy) -> float:
        return strategy.calculate_penalty(110, 100)

    assert use_strategy(HighwayPenaltyStrategy()) == 1506.0
    assert use_strategy(FixedPenaltyStrategy()) == 42.0


def test_details_fit_existing_event_without_changing_it():
    result = HighwayPenaltyStrategy().calculate_details(130, 100)
    event = ViolationEvent(track_id=1, vehicle_type="car", speed=130, speed_limit=100,
                           fine_amount=result.fine_amount, penalty_points=result.penalty_points)
    assert event.fine_amount == 3135
    assert event.penalty_points == 15
    assert event.speed_excess_percentage == result.excess_percentage == 30


def test_project_policy_has_confirmed_rules():
    assert project_highway_policy().tiers == (
        PenaltyTier(10, 1506, 10, True), PenaltyTier(30, 3135, 15, True),
        PenaltyTier(50, 6439, 20, True),
    )
