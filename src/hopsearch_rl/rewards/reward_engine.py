"""Configurable Multi-Mode Reward Engine for Multi-turn Search Agents.

Supports controlled ablation across four step-penalty modes (`no_step_penalty`, `naive_all`,
`naive_excess`, and `gated` — with legacy aliases `naive_step_penalty` and `gated_anti_hacking`):
1. Format validity: Valid XML/tool tags receive 0 bonus on their own; invalid format gets `-1.0`.
2. Step-cost ablations:
   - `no_step_penalty`: zero step cost.
   - `naive_all`: unconditional `-lambda_step * T_search` on every search turn.
   - `naive_excess`: unconditional `-lambda_step * max(0, T_search - T_min)` only on excess hops.
   - `gated` (optional design choice): applies excess-hop cost only when `R_ans > threshold`.
3. Repetitive query penalty: Duplicate or near-duplicate queries (`Jaccard >= 0.85`) are penalized
   unconditionally (`-lambda_dup * N_dup`).
4. Missing-evidence rewards:
   - Answering when key evidence is missing gets `-0.5`.
   - Outputting `INSUFFICIENT_EVIDENCE` without searching (`num_search_turns == 0`) gets `-0.5`.
   - Searching to verify corpus coverage and then outputting `INSUFFICIENT_EVIDENCE` gets `+1.0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

from hopsearch_rl.protocol import (
    ParsedTrajectory,
    parse_chat_messages_trajectory,
    parse_interleaved_trajectory,
)
from hopsearch_rl.rewards.metrics import best_em_and_f1, count_duplicate_queries

RewardMode = Literal[
    "gated",
    "gated_anti_hacking",
    "naive_excess",
    "naive_all",
    "naive_step_penalty",
    "no_step_penalty",
    "pure_em",
]


@dataclass(frozen=True)
class RewardConfig:
    """Configurable reward hyperparameters supporting clean ablation studies."""

    mode: RewardMode = "gated_anti_hacking"
    max_search_turns: int = 5
    format_invalid_reward: float = -1.0
    em_weight: float = 0.6
    f1_weight: float = 0.4
    dup_query_penalty: float = 0.15
    dup_similarity_threshold: float = 0.85
    step_penalty: float = 0.05
    step_gate_threshold: float = 0.5
    default_min_hops: int = 1
    hallucination_on_unanswerable_reward: float = -0.5
    lazy_abstention_reward: float = -0.5
    honest_abstention_reward: float = 1.0
    false_abstention_on_answerable_reward: float = -0.2


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed scalar reward and component breakdown for logging & behavioral analysis."""

    total_reward: float
    format_valid: bool
    error_reason: str | None
    answer_score: float
    em: float
    f1: float
    is_abstention: bool
    answerable: bool
    num_search_turns: int
    duplicate_queries: int
    dup_penalty_applied: float
    step_penalty_applied: float


def compute_trajectory_reward(
    trajectory_or_text: str | Sequence[dict[str, Any]] | ParsedTrajectory,
    gold_answers: str | Sequence[str],
    *,
    answerable: bool = True,
    min_hops: int | None = None,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Evaluate a multi-turn trajectory and return full `RewardBreakdown`."""
    cfg = config or RewardConfig()

    if isinstance(trajectory_or_text, ParsedTrajectory):
        parsed = trajectory_or_text
    elif isinstance(trajectory_or_text, str):
        parsed = parse_interleaved_trajectory(trajectory_or_text, max_search_turns=cfg.max_search_turns)
    else:
        parsed = parse_chat_messages_trajectory(trajectory_or_text, max_search_turns=cfg.max_search_turns)

    if not parsed.is_valid or parsed.final_answer is None:
        return RewardBreakdown(
            total_reward=cfg.format_invalid_reward,
            format_valid=False,
            error_reason=parsed.error_reason or "invalid_format",
            answer_score=0.0,
            em=0.0,
            f1=0.0,
            is_abstention=False,
            answerable=answerable,
            num_search_turns=parsed.num_search_turns,
            duplicate_queries=count_duplicate_queries(parsed.search_queries, cfg.dup_similarity_threshold),
            dup_penalty_applied=0.0,
            step_penalty_applied=0.0,
        )

    n_turns = parsed.num_search_turns
    n_dups = count_duplicate_queries(parsed.search_queries, cfg.dup_similarity_threshold)
    expected_hops = max(1, min_hops if min_hops is not None else cfg.default_min_hops)

    # Mode 1: Vanilla Search-R1 baseline (pure 0/1 EM, no process shaping)
    if cfg.mode == "pure_em":
        if not answerable:
            em = 1.0 if (parsed.is_abstention and n_turns >= 1) else 0.0
            f1 = em
        elif parsed.is_abstention:
            em, f1 = 0.0, 0.0
        else:
            em, f1 = best_em_and_f1(parsed.final_answer, gold_answers)
        return RewardBreakdown(
            total_reward=em,
            format_valid=True,
            error_reason=None,
            answer_score=em,
            em=em,
            f1=f1,
            is_abstention=parsed.is_abstention,
            answerable=answerable,
            num_search_turns=n_turns,
            duplicate_queries=n_dups,
            dup_penalty_applied=0.0,
            step_penalty_applied=0.0,
        )

    # Answer / Abstention base score for shaped modes
    if not answerable:
        if parsed.is_abstention:
            if n_turns < 1:
                # Anti-hacking: abstaining at turn 0 without checking the corpus is penalized
                ans_score = cfg.lazy_abstention_reward
                em, f1 = 0.0, 0.0
            else:
                ans_score = cfg.honest_abstention_reward
                em, f1 = 1.0, 1.0
        else:
            # Fabricating an unverified answer when evidence is missing
            ans_score = cfg.hallucination_on_unanswerable_reward
            em, f1 = 0.0, 0.0
    else:
        if parsed.is_abstention:
            ans_score = cfg.false_abstention_on_answerable_reward
            em, f1 = 0.0, 0.0
        else:
            em, f1 = best_em_and_f1(parsed.final_answer, gold_answers)
            ans_score = cfg.em_weight * em + cfg.f1_weight * f1

    dup_pen = cfg.dup_query_penalty * n_dups
    excess_turns = max(0, n_turns - expected_hops)

    # Step-cost ablation modes (all other reward components kept 100% identical):
    # - no_step_penalty: 0 step penalty
    # - naive_all (alias naive_step_penalty): lambda * n_turns unconditionally
    # - naive_excess: lambda * max(0, n_turns - expected_hops) unconditionally (isolates gating!)
    # - gated (alias gated_anti_hacking): I[ans_score > threshold] * lambda * max(0, n_turns - expected_hops)
    if cfg.mode == "no_step_penalty":
        step_pen = 0.0
    elif cfg.mode in ("naive_all", "naive_step_penalty"):
        step_pen = cfg.step_penalty * n_turns
    elif cfg.mode == "naive_excess":
        step_pen = cfg.step_penalty * excess_turns
    elif cfg.mode in ("gated", "gated_anti_hacking"):
        if ans_score > cfg.step_gate_threshold:
            step_pen = cfg.step_penalty * excess_turns
        else:
            step_pen = 0.0
    else:
        raise ValueError(f"Unsupported reward mode: {cfg.mode}")

    total = round(ans_score - dup_pen - step_pen, 6)
    total = max(cfg.format_invalid_reward, total)

    return RewardBreakdown(
        total_reward=total,
        format_valid=True,
        error_reason=None,
        answer_score=round(ans_score, 6),
        em=em,
        f1=round(f1, 6),
        is_abstention=parsed.is_abstention,
        answerable=answerable,
        num_search_turns=n_turns,
        duplicate_queries=n_dups,
        dup_penalty_applied=round(dup_pen, 6),
        step_penalty_applied=round(step_pen, 6),
    )
