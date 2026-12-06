"""Standard HotpotQA / SQuAD answer metrics and query redundancy detectors."""

from __future__ import annotations

from collections import Counter
import re
import string
from typing import Sequence

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation, articles, and extra whitespace (HotpotQA standard)."""
    s = text.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)

    # HotpotQA special rule: yes/no/noanswer cannot partially match other tokens
    if pred_norm in {"yes", "no", "noanswer"} and pred_norm != gt_norm:
        return 0.0
    if gt_norm in {"yes", "no", "noanswer"} and pred_norm != gt_norm:
        return 0.0

    pred_tokens = pred_norm.split()
    gt_tokens = gt_norm.split()
    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2.0 * precision * recall / (precision + recall)


def best_em_and_f1(prediction: str, gold_answers: str | Sequence[str]) -> tuple[float, float]:
    """Compute maximum (EM, F1) across one or more acceptable ground-truth aliases."""
    aliases = [gold_answers] if isinstance(gold_answers, str) else list(gold_answers)
    if not aliases:
        return 0.0, 0.0
    best_em = max(exact_match_score(prediction, gt) for gt in aliases)
    best_f1 = max(token_f1_score(prediction, gt) for gt in aliases)
    return best_em, best_f1


def query_jaccard_similarity(q1: str, q2: str) -> float:
    t1 = set(normalize_answer(q1).split())
    t2 = set(normalize_answer(q2).split())
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


def count_duplicate_queries(queries: Sequence[str], similarity_threshold: float = 0.85) -> int:
    """Count redundant search queries that repeat or nearly duplicate an earlier query in the same rollout."""
    if len(queries) <= 1:
        return 0
    dup_count = 0
    seen: list[str] = []
    for q in queries:
        if any(query_jaccard_similarity(q, prev) >= similarity_threshold for prev in seen):
            dup_count += 1
        else:
            seen.append(q)
    return dup_count
