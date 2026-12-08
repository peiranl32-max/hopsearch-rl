"""Standard custom reward entrypoint compatible with `verl` (`custom_reward_function.path`)."""

from __future__ import annotations

import os
from typing import Any

from hopsearch_rl.rewards.reward_engine import RewardConfig, RewardMode, compute_trajectory_reward


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    reward_mode: RewardMode = "gated_anti_hacking",
) -> dict[str, Any]:
    """Entrypoint invoked by `verl` RewardManager after multi-turn rollouts finish.

    Supports overriding reward mode via `HOPSEARCH_REWARD_MODE` environment variable
    (`gated_anti_hacking` | `naive_step_penalty` | `pure_em`) for clean reward ablations.
    """
    extra = extra_info or {}

    if isinstance(ground_truth, dict):
        target = ground_truth.get("target", ground_truth.get("answers", ""))
        answerable = bool(ground_truth.get("answerable", extra.get("answerable", True)))
        min_hops = int(ground_truth.get("num_hops", extra.get("num_hops", 1)))
    else:
        target = ground_truth
        answerable = bool(extra.get("answerable", True))
        min_hops = int(extra.get("num_hops", 1))

    env_mode = os.environ.get("HOPSEARCH_REWARD_MODE", reward_mode)
    mode_override: Any = extra.get("reward_mode", env_mode)
    cfg = RewardConfig(mode=mode_override)

    breakdown = compute_trajectory_reward(
        solution_str,
        target,
        answerable=answerable,
        min_hops=min_hops,
        config=cfg,
    )

    return {
        "score": breakdown.total_reward,
        "format_valid": float(breakdown.format_valid),
        "em": breakdown.em,
        "f1": breakdown.f1,
        "answer_score": breakdown.answer_score,
        "num_search_turns": float(breakdown.num_search_turns),
        "duplicate_queries": float(breakdown.duplicate_queries),
        "is_abstention": float(breakdown.is_abstention),
        "answerable": float(breakdown.answerable),
        "answerable_zero_search": float(breakdown.answerable and breakdown.num_search_turns == 0),
        "data_source": data_source,
    }
