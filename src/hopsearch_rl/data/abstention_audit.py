"""Abstention leakage auditor and paired full-vs-masked benchmark builder."""

from __future__ import annotations

import random
import re
from typing import Any, Literal, Sequence

from hopsearch_rl.data.schema import CorpusPassage, MultiHopExample
from hopsearch_rl.retrieval.index_engine import BM25Index
from hopsearch_rl.rewards.metrics import normalize_answer

AuditAction = Literal["exclude", "relabel", "report_only"]


def _contains_normalized_answer(gold_answers: Sequence[str], doc_text: str) -> str | None:
    norm_doc = f" {normalize_answer(doc_text)} "
    for ans in gold_answers:
        norm_ans = normalize_answer(ans)
        if not norm_ans or len(norm_ans) < 2:
            continue
        if f" {norm_ans} " in norm_doc:
            return ans
    return None


def _is_binary_yes_no(gold_answers: Sequence[str]) -> bool:
    return any(normalize_answer(a) in {"yes", "no"} for a in gold_answers)


def audit_abstention_leakage(
    examples: Sequence[MultiHopExample],
    passages: Sequence[CorpusPassage],
    *,
    index: BM25Index | None = None,
    action: AuditAction = "exclude",
    search_topk: int = 20,
) -> tuple[list[MultiHopExample], dict[str, Any]]:
    """Audit `answerable=False` items to verify gold answers do not leak in non-withheld passages.

    Checks:
    1. Binary `yes`/`no` questions (trivial 50% guess / high unwithheld implication risk).
    2. Remaining non-withheld `supporting_titles` passages.
    3. Top-K BM25 hits on `(question + answers)` with `exclude_titles=withheld_titles`.
    """
    bm25 = index or BM25Index([p.to_dict() for p in passages])
    title_map: dict[str, CorpusPassage] = {p.title.strip().lower(): p for p in passages}

    cleaned: list[MultiHopExample] = []
    flagged: list[dict[str, Any]] = []
    leaked_count = 0
    binary_count = 0
    checked = 0

    for ex in examples:
        if ex.answerable:
            cleaned.append(ex)
            continue

        checked += 1
        withheld_norm = {t.strip().lower() for t in ex.withheld_titles}

        if _is_binary_yes_no(ex.answers):
            binary_count += 1
            flagged.append(
                {
                    "sample_id": ex.sample_id,
                    "reason": "binary_yes_no_answer",
                    "matched_title": None,
                    "matched_answer": ex.answers[0] if ex.answers else "",
                }
            )
            if action == "relabel":
                cleaned.append(_relabel_as_answerable(ex))
            elif action == "report_only":
                cleaned.append(ex)
            continue

        leak_title: str | None = None
        leak_ans: str | None = None

        # 1. Inspect non-withheld supporting passages directly
        for t in ex.supporting_titles:
            t_norm = t.strip().lower()
            if t_norm in withheld_norm:
                continue
            p = title_map.get(t_norm)
            if p is not None:
                hit_ans = _contains_normalized_answer(ex.answers, f"{p.title}\n{p.text}")
                if hit_ans is not None:
                    leak_title = p.title
                    leak_ans = hit_ans
                    break

        # 2. Inspect BM25 top-K non-withheld corpus candidates using question & answer terms
        if leak_ans is None:
            probe_queries = [ex.question, f"{ex.question} {' '.join(ex.answers)}"]
            for pq_text in probe_queries:
                hits = bm25.search(pq_text, topk=search_topk, exclude_titles=ex.withheld_titles)
                for h in hits:
                    hit_ans = _contains_normalized_answer(ex.answers, f"{h.title}\n{h.text}")
                    if hit_ans is not None:
                        leak_title = h.title
                        leak_ans = hit_ans
                        break
                if leak_ans is not None:
                    break

        if leak_ans is not None:
            leaked_count += 1
            flagged.append(
                {
                    "sample_id": ex.sample_id,
                    "reason": "answer_leaked_in_non_withheld_doc",
                    "matched_title": leak_title,
                    "matched_answer": leak_ans,
                }
            )
            if action == "relabel":
                cleaned.append(_relabel_as_answerable(ex))
            elif action == "report_only":
                cleaned.append(ex)
            continue

        cleaned.append(ex)

    kept_unanswerable = sum(1 for ex in cleaned if not ex.answerable)
    report = {
        "action": action,
        "total_examples_input": len(examples),
        "total_examples_output": len(cleaned),
        "total_unanswerable_checked": checked,
        "leaked_count": leaked_count,
        "binary_yes_no_count": binary_count,
        "flagged_total": len(flagged),
        "clean_unanswerable_kept": kept_unanswerable,
        "flagged_samples": flagged[:100],
    }
    return cleaned, report


def _relabel_as_answerable(ex: MultiHopExample) -> MultiHopExample:
    clean_id = re.sub(r"_abstain$", "", ex.sample_id)
    return MultiHopExample(
        sample_id=clean_id,
        question=ex.question,
        answers=ex.answers,
        supporting_titles=ex.supporting_titles,
        num_hops=ex.num_hops,
        answerable=True,
        withheld_titles=(),
        dataset_name=ex.dataset_name,
        split=ex.split,
        question_type="relabeled_from_leak_audit",
    )


def build_paired_abstention_examples(
    examples: Sequence[MultiHopExample],
    passages: Sequence[CorpusPassage],
    *,
    index: BM25Index | None = None,
    n_pairs: int = 50,
    seed: int = 42,
) -> tuple[list[MultiHopExample], list[MultiHopExample]]:
    """Construct up to `n_pairs` clean paired examples: full-evidence vs missing-final-hop twin."""
    bm25 = index or BM25Index([p.to_dict() for p in passages])
    rng = random.Random(seed)
    candidates = [
        ex
        for ex in examples
        if ex.answerable and len(ex.supporting_titles) >= 2 and not _is_binary_yes_no(ex.answers)
    ]
    rng.shuffle(candidates)

    full_twins: list[MultiHopExample] = []
    masked_twins: list[MultiHopExample] = []

    for ex in candidates:
        if len(full_twins) >= n_pairs:
            break
        probe_masked = MultiHopExample(
            sample_id=f"{ex.sample_id}_masked",
            question=ex.question,
            answers=ex.answers,
            supporting_titles=ex.supporting_titles,
            num_hops=ex.num_hops,
            answerable=False,
            withheld_titles=(ex.supporting_titles[-1],),
            dataset_name=ex.dataset_name,
            split="paired_masked",
            question_type="paired_abstention",
        )
        cleaned, _ = audit_abstention_leakage([probe_masked], passages, index=bm25, action="exclude")
        if not cleaned:
            continue

        pair_idx = len(full_twins)
        full_twins.append(
            MultiHopExample(
                sample_id=f"pair_{pair_idx:03d}__{ex.sample_id}",
                question=ex.question,
                answers=ex.answers,
                supporting_titles=ex.supporting_titles,
                num_hops=ex.num_hops,
                answerable=True,
                withheld_titles=(),
                dataset_name=ex.dataset_name,
                split="paired_full",
                question_type="paired_full",
            )
        )
        masked_twins.append(
            MultiHopExample(
                sample_id=f"pair_{pair_idx:03d}__{ex.sample_id}",
                question=ex.question,
                answers=ex.answers,
                supporting_titles=ex.supporting_titles,
                num_hops=ex.num_hops,
                answerable=False,
                withheld_titles=(ex.supporting_titles[-1],),
                dataset_name=ex.dataset_name,
                split="paired_masked",
                question_type="paired_masked",
            )
        )

    return full_twins, masked_twins
