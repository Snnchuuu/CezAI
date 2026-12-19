"""Configurable penalty policies and strategies (not a current legal tariff)."""

from cezai.penalty.policy import PenaltyPolicy, PenaltyResult, PenaltyTier, project_highway_policy
from cezai.penalty.strategies import HighwayPenaltyStrategy

__all__ = [
    "PenaltyPolicy", "PenaltyResult", "PenaltyTier", "HighwayPenaltyStrategy",
    "project_highway_policy",
]
