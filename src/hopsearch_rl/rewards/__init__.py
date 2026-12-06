"""Reward metrics, gated anti-hacking reward engine, and verl integration."""

from .metrics import best_em_and_f1, count_duplicate_queries, normalize_answer
from .reward_engine import RewardBreakdown, RewardConfig, compute_trajectory_reward
from .verl_reward import compute_score

__all__ = [
    "RewardBreakdown",
    "RewardConfig",
    "best_em_and_f1",
    "compute_score",
    "compute_trajectory_reward",
    "count_duplicate_queries",
    "normalize_answer",
]
