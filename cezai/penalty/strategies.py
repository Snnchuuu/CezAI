"""Penalty strategy implementing the existing float-returning contract."""

from cezai.core.interfaces import IPenaltyStrategy
from cezai.penalty.policy import PenaltyPolicy, PenaltyResult, project_highway_policy


class HighwayPenaltyStrategy(IPenaltyStrategy):
    def __init__(self, policy: PenaltyPolicy | None = None) -> None:
        self.policy = project_highway_policy() if policy is None else policy

    @property
    def policy(self) -> PenaltyPolicy:
        return self._policy

    @policy.setter
    def policy(self, value: PenaltyPolicy) -> None:
        if not isinstance(value, PenaltyPolicy):
            raise TypeError("policy must be a PenaltyPolicy.")
        self._policy = value

    def calculate_penalty(self, speed: float, speed_limit: float) -> float:
        return self.calculate_details(speed, speed_limit).fine_amount

    def calculate_details(self, speed: float, speed_limit: float) -> PenaltyResult:
        return self.policy.evaluate(speed, speed_limit)
