"""Process-level behavioral diagnostics for verifying multi-step policy learning.

Goes beyond aggregate EM/F1 to quantify whether RL genuinely improved sequential decision-making:
1. Search Recovery Rate: Fraction of cases where Turn-1 search missed supporting evidence,
   yet the agent adapted its query in Turn >= 2 to successfully recover gold supporting docs.
2. Adaptive Turn Scaling: Mean search turns stratified by question complexity (`1-hop`, `2-hop`, `3+-hop`).
3. Duplicate Query Rate: Trajectory-level rate of redundant repeated searches.
4. Abstention Precision / Recall / F1: Anti-hallucination reliability on missing-evidence subsets.
5. Zero-Variance Group Ratio: Fraction of prompt rollout groups where all `G` rollouts got identical
   rewards (`std == 0`), diagnosing gradient starvation (GRPO vs DAPO Dynamic Sampling).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Sequence

from hopsearch_rl.protocol import ParsedTrajectory, parse_interleaved_trajectory
from hopsearch_rl.rewards.reward_engine import RewardConfig, compute_trajectory_reward


@dataclass(frozen=True)
class TrajectoryEvalRecord:
    """Single evaluated sample with ground-truth metadata and rollout trajectory."""

    sample_id: str
    question: str
    response_text: str
    gold_answers: tuple[str, ...]
    supporting_titles: tuple[str, ...] = ()
    num_hops: int = 2
    answerable: bool = True
    dataset_name: str = "hotpotqa"


def compute_zero_variance_group_ratio(group_rewards: Sequence[Sequence[float]], eps: float = 1e-6) -> float:
    """Compute fraction of rollout groups (`G` samples per prompt) with zero reward standard deviation."""
    if not group_rewards:
        return 0.0
    zero_var = 0
    for rewards in group_rewards:
        if not rewards:
            zero_var += 1
            continue
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        if math.sqrt(var_r) <= eps:
            zero_var += 1
    return round(zero_var / len(group_rewards), 6)


def _normalize_title(title: str) -> str:
    return " ".join(title.lower().strip().split())


def compute_behavioral_diagnostics(
    records: Sequence[TrajectoryEvalRecord],
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Compute comprehensive accuracy, OOD breakdown, and multi-step behavioral metrics."""
    if not records:
        return {"num_samples": 0}

    cfg = reward_config or RewardConfig()
    total = len(records)
    valid_count = 0
    total_reward = 0.0

    ans_em_list: list[float] = []
    ans_f1_list: list[float] = []

    # Abstention confusion counts (positive = unanswerable / should abstain)
    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0

    total_search_turns = 0
    trajectories_with_dup = 0
    turns_by_hop: dict[str, list[int]] = defaultdict(list)
    em_by_dataset: dict[str, list[float]] = defaultdict(list)

    # Search recovery tracking (on answerable samples with annotated supporting_titles)
    turn1_missed_opportunities = 0
    later_turn_recovered = 0
    full_support_recall_list: list[float] = []

    for rec in records:
        parsed: ParsedTrajectory = parse_interleaved_trajectory(
            rec.response_text, max_search_turns=cfg.max_search_turns
        )
        rb = compute_trajectory_reward(
            parsed,
            rec.gold_answers,
            answerable=rec.answerable,
            min_hops=rec.num_hops,
            config=cfg,
        )

        if rb.format_valid:
            valid_count += 1
        total_reward += rb.total_reward
        total_search_turns += rb.num_search_turns
        if rb.duplicate_queries > 0:
            trajectories_with_dup += 1

        hop_bucket = f"{rec.num_hops}_hop" if rec.num_hops <= 2 else "3plus_hop"
        turns_by_hop[hop_bucket].append(rb.num_search_turns)
        em_by_dataset[rec.dataset_name].append(rb.em)

        if rec.answerable:
            ans_em_list.append(rb.em)
            ans_f1_list.append(rb.f1)
            if rb.is_abstention:
                abstain_fp += 1
        else:
            if rb.is_abstention and rb.num_search_turns >= 1:
                abstain_tp += 1
            else:
                abstain_fn += 1

        # Evaluate supporting document recall & multi-step query recovery
        gold_set = {_normalize_title(t) for t in rec.supporting_titles if t.strip()}
        if rec.answerable and gold_set and parsed.steps:
            search_steps = [s for s in parsed.steps if s.action_type == "search"]
            if search_steps:
                turn1_hits = {_normalize_title(t) for t in search_steps[0].retrieved_titles} & gold_set
                all_hits: set[str] = set()
                for s in search_steps:
                    all_hits |= {_normalize_title(t) for t in s.retrieved_titles} & gold_set

                full_support_recall_list.append(len(all_hits) / len(gold_set))

                missing_after_turn1 = gold_set - turn1_hits
                if missing_after_turn1:
                    turn1_missed_opportunities += 1
                    later_hits: set[str] = set()
                    for s in search_steps[1:]:
                        later_hits |= {_normalize_title(t) for t in s.retrieved_titles} & missing_after_turn1
                    if later_hits:
                        later_turn_recovered += 1
            else:
                full_support_recall_list.append(0.0)

    abstain_prec = abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) > 0 else 0.0
    abstain_rec = abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) > 0 else 0.0
    abstain_f1 = (
        2 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec)
        if (abstain_prec + abstain_rec) > 0
        else 0.0
    )

    recovery_rate = (
        later_turn_recovered / turn1_missed_opportunities
        if turn1_missed_opportunities > 0
        else None
    )

    return {
        "num_samples": total,
        "format_valid_rate": round(valid_count / total, 4),
        "mean_reward": round(total_reward / total, 4),
        "answerable_em": round(sum(ans_em_list) / len(ans_em_list), 4) if ans_em_list else 0.0,
        "answerable_f1": round(sum(ans_f1_list) / len(ans_f1_list), 4) if ans_f1_list else 0.0,
        "abstention_precision": round(abstain_prec, 4),
        "abstention_recall": round(abstain_rec, 4),
        "abstention_f1": round(abstain_f1, 4),
        "avg_search_turns": round(total_search_turns / total, 4),
        "duplicate_query_trajectory_rate": round(trajectories_with_dup / total, 4),
        "supporting_doc_recall": (
            round(sum(full_support_recall_list) / len(full_support_recall_list), 4)
            if full_support_recall_list
            else None
        ),
        "search_recovery_rate": round(recovery_rate, 4) if recovery_rate is not None else None,
        "avg_turns_by_hop": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(turns_by_hop.items())
        },
        "em_by_dataset": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(em_by_dataset.items())
        },
    }
