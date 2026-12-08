"""Process-level behavioral diagnostics, per-sample audit rows, and paired bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import random
import re
from typing import Any, Sequence

from hopsearch_rl.eval.extraction import extract_answer_loose
from hopsearch_rl.protocol import (
    ABSTAIN_TOKEN,
    ParsedTrajectory,
    extract_all_observation_texts,
    parse_interleaved_trajectory,
)
from hopsearch_rl.rewards.metrics import best_em_and_f1
from hopsearch_rl.rewards.reward_engine import RewardConfig, compute_trajectory_reward

BOOTSTRAP_UNCERTAINTY_NOTE = (
    "Paired bootstrap 95% CI reflects evaluation-sample uncertainty only, not multi-seed training variance."
)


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
    withheld_titles: tuple[str, ...] = ()
    retrieved_tokens: int | None = None
    retrieved_titles_per_turn: tuple[tuple[str, ...], ...] | None = None
    structured_trajectory: tuple[dict[str, Any], ...] | None = None


def estimate_token_count(text: str) -> int:
    """Deterministic whitespace-delimited token count proxy for cross-paradigm retrieval cost."""
    return len(re.findall(r"\S+", text)) if text else 0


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


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute percentile 95% bootstrap confidence interval for a list of per-sample scores."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0, "uncertainty_note": BOOTSTRAP_UNCERTAINTY_NOTE}
    mean_val = sum(values) / n
    if n == 1:
        return {
            "mean": round(mean_val, 4),
            "ci95_low": round(mean_val, 4),
            "ci95_high": round(mean_val, 4),
            "n": 1,
            "uncertainty_note": BOOTSTRAP_UNCERTAINTY_NOTE,
        }
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    return {
        "mean": round(mean_val, 4),
        "ci95_low": round(means[lo_idx], 4),
        "ci95_high": round(means[hi_idx], 4),
        "n": n,
        "uncertainty_note": BOOTSTRAP_UNCERTAINTY_NOTE,
    }


def paired_bootstrap_diff_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CI for `mean(values_b - values_a)` across aligned sample IDs."""
    if len(values_a) != len(values_b):
        raise ValueError(f"Paired bootstrap requires equal lengths, got {len(values_a)} vs {len(values_b)}.")
    diffs = [b - a for a, b in zip(values_a, values_b)]
    res = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    res["diff_mean"] = res.pop("mean")
    return res


def _normalize_title(title: str) -> str:
    return " ".join(title.lower().strip().split())


def build_per_sample_eval_row(
    rec: TrajectoryEvalRecord,
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Produce complete per-sample JSONL audit row with all 17+ required diagnostic fields."""
    cfg = reward_config or RewardConfig()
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

    loose_ans, extraction_failed = extract_answer_loose(
        rec.response_text, max_search_turns=cfg.max_search_turns
    )
    did_abstain_loose = (not extraction_failed) and (loose_ans.strip().upper() == ABSTAIN_TOKEN)

    if extraction_failed:
        loose_em, loose_f1 = 0.0, 0.0
    elif not rec.answerable:
        loose_em = 1.0 if (did_abstain_loose and rb.num_search_turns >= 1) else 0.0
        loose_f1 = loose_em
    elif did_abstain_loose:
        loose_em, loose_f1 = 0.0, 0.0
    else:
        loose_em, loose_f1 = best_em_and_f1(loose_ans, rec.gold_answers)

    obs_texts = extract_all_observation_texts(rec.response_text)
    if rec.retrieved_tokens is not None:
        ret_tokens = int(rec.retrieved_tokens)
    else:
        ret_tokens = sum(estimate_token_count(t) for t in obs_texts)

    if rec.retrieved_titles_per_turn is not None:
        titles_per_turn = [list(t) for t in rec.retrieved_titles_per_turn]
    else:
        titles_per_turn = [list(s.retrieved_titles) for s in parsed.steps if s.action_type == "search"]

    if rec.structured_trajectory is not None:
        traj_payload: Any = list(rec.structured_trajectory)
    else:
        traj_payload = {
            "steps": [
                {
                    "turn": s.turn_index,
                    "action": s.action_type,
                    "content": s.action_content,
                    "retrieved_titles": list(s.retrieved_titles),
                }
                for s in parsed.steps
            ],
            "raw_text": rec.response_text,
        }

    return {
        "sample_id": rec.sample_id,
        "dataset": rec.dataset_name,
        "num_hops": rec.num_hops,
        "answerable": rec.answerable,
        "withheld_titles": list(rec.withheld_titles),
        "trajectory": traj_payload,
        "num_searches": rb.num_search_turns,
        "retrieved_tokens": ret_tokens,
        "retrieved_titles_per_turn": titles_per_turn,
        "format_valid": bool(rb.format_valid),
        "strict_answer": (parsed.final_answer or "") if rb.format_valid else "",
        "loose_answer": loose_ans,
        "extraction_failed": bool(extraction_failed),
        "strict_em": float(rb.em),
        "loose_em": float(loose_em),
        "strict_f1": round(float(rb.f1), 6),
        "loose_f1": round(float(loose_f1), 6),
        "should_abstain": not rec.answerable,
        "did_abstain_strict": bool(rb.format_valid and parsed.is_abstention),
        "did_abstain_loose": bool(did_abstain_loose),
        "error_reason": rb.error_reason,
        "total_reward": rb.total_reward,
        "duplicate_queries": rb.duplicate_queries,
    }


def _prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def compute_behavioral_diagnostics(
    records: Sequence[TrajectoryEvalRecord],
    reward_config: RewardConfig | None = None,
    *,
    require_search_for_abstention: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute comprehensive accuracy, dataset-level abstention P/R/F1, CIs, and behavioral metrics."""
    if not records:
        return {"num_samples": 0}

    cfg = reward_config or RewardConfig()
    total = len(records)

    valid_count = 0
    extraction_failed_count = 0
    total_reward = 0.0
    total_search_turns = 0
    total_retrieved_tokens = 0
    trajectories_with_dup = 0

    overall_strict_em_list: list[float] = []
    overall_loose_em_list: list[float] = []
    overall_strict_f1_list: list[float] = []
    overall_loose_f1_list: list[float] = []

    ans_strict_em: list[float] = []
    ans_strict_f1: list[float] = []
    ans_loose_em: list[float] = []
    ans_loose_f1: list[float] = []
    ans_zero_search = 0

    strict_tp = strict_fp = strict_fn = 0
    loose_tp = loose_fp = loose_fn = 0

    turns_by_hop: dict[str, list[int]] = defaultdict(list)
    em_by_dataset: dict[str, list[float]] = defaultdict(list)
    loose_em_by_dataset: dict[str, list[float]] = defaultdict(list)

    turn1_missed_opportunities = 0
    later_turn_recovered = 0
    full_support_recall_list: list[float] = []

    for rec in records:
        row = build_per_sample_eval_row(rec, reward_config=cfg)
        parsed = parse_interleaved_trajectory(rec.response_text, max_search_turns=cfg.max_search_turns)

        if row["format_valid"]:
            valid_count += 1
        if row["extraction_failed"]:
            extraction_failed_count += 1
        total_reward += float(row["total_reward"])
        total_search_turns += int(row["num_searches"])
        total_retrieved_tokens += int(row["retrieved_tokens"])
        if int(row["duplicate_queries"]) > 0:
            trajectories_with_dup += 1

        overall_strict_em_list.append(float(row["strict_em"]))
        overall_loose_em_list.append(float(row["loose_em"]))
        overall_strict_f1_list.append(float(row["strict_f1"]))
        overall_loose_f1_list.append(float(row["loose_f1"]))

        hop_bucket = f"{rec.num_hops}_hop" if rec.num_hops <= 2 else "3plus_hop"
        turns_by_hop[hop_bucket].append(int(row["num_searches"]))
        em_by_dataset[rec.dataset_name].append(float(row["strict_em"]))
        loose_em_by_dataset[rec.dataset_name].append(float(row["loose_em"]))

        if rec.answerable:
            ans_strict_em.append(float(row["strict_em"]))
            ans_strict_f1.append(float(row["strict_f1"]))
            ans_loose_em.append(float(row["loose_em"]))
            ans_loose_f1.append(float(row["loose_f1"]))
            if int(row["num_searches"]) == 0:
                ans_zero_search += 1
            if row["did_abstain_strict"]:
                strict_fp += 1
            if row["did_abstain_loose"]:
                loose_fp += 1
        else:
            has_searched = int(row["num_searches"]) >= 1 or not require_search_for_abstention
            if row["did_abstain_strict"] and has_searched:
                strict_tp += 1
            else:
                strict_fn += 1
            if row["did_abstain_loose"] and has_searched:
                loose_tp += 1
            else:
                loose_fn += 1

        # Supporting doc recall & turn-2+ recovery rate
        gold_set = {_normalize_title(t) for t in rec.supporting_titles if t.strip()}
        if rec.answerable and gold_set:
            turn_titles = row["retrieved_titles_per_turn"]
            if turn_titles:
                turn1_hits = {_normalize_title(t) for t in turn_titles[0]} & gold_set
                all_hits: set[str] = set()
                for tlist in turn_titles:
                    all_hits |= {_normalize_title(t) for t in tlist} & gold_set
                full_support_recall_list.append(len(all_hits) / len(gold_set))

                missing_after_turn1 = gold_set - turn1_hits
                if missing_after_turn1 and len(turn_titles) > 1:
                    turn1_missed_opportunities += 1
                    later_hits: set[str] = set()
                    for tlist in turn_titles[1:]:
                        later_hits |= {_normalize_title(t) for t in tlist} & missing_after_turn1
                    if later_hits:
                        later_turn_recovered += 1
                elif missing_after_turn1 and parsed.steps:
                    turn1_missed_opportunities += 1
            else:
                full_support_recall_list.append(0.0)

    s_prec, s_rec, s_f1 = _prf1(strict_tp, strict_fp, strict_fn)
    l_prec, l_rec, l_f1 = _prf1(loose_tp, loose_fp, loose_fn)

    recovery_rate = (
        later_turn_recovered / turn1_missed_opportunities
        if turn1_missed_opportunities > 0
        else None
    )

    overall_strict_ci = bootstrap_ci(overall_strict_em_list, n_resamples=n_bootstrap, seed=seed)
    overall_loose_ci = bootstrap_ci(overall_loose_em_list, n_resamples=n_bootstrap, seed=seed)

    return {
        "num_samples": total,
        "num_answerable": len(ans_strict_em),
        "num_unanswerable": total - len(ans_strict_em),
        "format_valid_rate": round(valid_count / total, 4),
        "extraction_failed_rate": round(extraction_failed_count / total, 4),
        "mean_reward": round(total_reward / total, 4),
        # Unified full-dataset metrics (including honest abstention on unanswerable)
        "overall_strict_em": round(sum(overall_strict_em_list) / total, 4),
        "overall_loose_em": round(sum(overall_loose_em_list) / total, 4),
        "overall_strict_f1": round(sum(overall_strict_f1_list) / total, 4),
        "overall_loose_f1": round(sum(overall_loose_f1_list) / total, 4),
        "overall_strict_em_ci95": overall_strict_ci,
        "overall_loose_em_ci95": overall_loose_ci,
        # Answerable subset metrics
        "answerable_em": round(sum(ans_strict_em) / len(ans_strict_em), 4) if ans_strict_em else 0.0,
        "answerable_f1": round(sum(ans_strict_f1) / len(ans_strict_f1), 4) if ans_strict_f1 else 0.0,
        "answerable_loose_em": round(sum(ans_loose_em) / len(ans_loose_em), 4) if ans_loose_em else 0.0,
        "answerable_loose_f1": round(sum(ans_loose_f1) / len(ans_loose_f1), 4) if ans_loose_f1 else 0.0,
        "answerable_zero_search_rate": round(ans_zero_search / len(ans_strict_em), 4) if ans_strict_em else 0.0,
        # Corpus-level abstention P / R / F1
        "abstention_precision": s_prec,
        "abstention_recall": s_rec,
        "abstention_f1": s_f1,
        "abstention_loose_precision": l_prec,
        "abstention_loose_recall": l_rec,
        "abstention_loose_f1": l_f1,
        # Retrieval & multi-step dynamics
        "avg_search_turns": round(total_search_turns / total, 4),
        "avg_retrieved_tokens": round(total_retrieved_tokens / total, 2),
        "duplicate_query_trajectory_rate": round(trajectories_with_dup / total, 4),
        "supporting_doc_recall": (
            round(sum(full_support_recall_list) / len(full_support_recall_list), 4)
            if full_support_recall_list
            else None
        ),
        "search_recovery_rate": round(recovery_rate, 4) if recovery_rate is not None else None,
        "avg_turns_by_hop": {k: round(sum(v) / len(v), 4) for k, v in sorted(turns_by_hop.items())},
        "em_by_dataset": {k: round(sum(v) / len(v), 4) for k, v in sorted(em_by_dataset.items())},
        "loose_em_by_dataset": {k: round(sum(v) / len(v), 4) for k, v in sorted(loose_em_by_dataset.items())},
        "uncertainty_note": BOOTSTRAP_UNCERTAINTY_NOTE,
    }
