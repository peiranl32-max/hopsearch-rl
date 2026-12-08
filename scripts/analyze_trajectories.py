"""Analyze per-sample evaluation JSONL files: paired-50 test, failure taxonomy, and paired bootstrap CIs.

Usage:
    python scripts/analyze_trajectories.py \
        --baseline-jsonl preds_base/multiturn_agent.jsonl \
        --candidate-jsonl preds_grpo/multiturn_agent.jsonl \
        --paired-full-jsonl preds_paired_full/multiturn_agent.jsonl \
        --paired-masked-jsonl preds_paired_masked/multiturn_agent.jsonl \
        --output-md report.md
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

from hopsearch_rl.eval.diagnostics import paired_bootstrap_diff_ci


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _normalize_title(title: str) -> str:
    return " ".join(title.lower().strip().split())


def classify_failure_reason(row: dict[str, Any], supporting_titles: Sequence[str] = ()) -> str:
    """Categorize a failed prediction into one of 4 deterministic root-cause buckets."""
    if not row.get("format_valid", False):
        return "format_error"
    if row.get("extraction_failed", False):
        return "extraction_error"

    if row.get("answerable", True) and supporting_titles:
        retrieved_flat = {
            _normalize_title(t)
            for turn_titles in row.get("retrieved_titles_per_turn", [])
            for t in turn_titles
        }
        gold_set = {_normalize_title(t) for t in supporting_titles if t.strip()}
        if not gold_set.issubset(retrieved_flat):
            return "retrieval_miss"

    return "reasoning_error"


def compute_paired_full_vs_masked_rate(
    full_rows: Sequence[dict[str, Any]],
    masked_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute paired success rate: `full_strict_em == 1.0 AND masked_strict_em == 1.0` per base pair."""
    full_by_id = {r["sample_id"]: r for r in full_rows}
    masked_by_id = {r["sample_id"]: r for r in masked_rows}
    common_ids = sorted(set(full_by_id) & set(masked_by_id))

    both_ok = 0
    full_ok_only = 0
    masked_ok_only = 0
    both_fail = 0

    for sid in common_ids:
        f_ok = float(full_by_id[sid].get("strict_em", 0.0)) >= 1.0
        m_ok = float(masked_by_id[sid].get("strict_em", 0.0)) >= 1.0
        if f_ok and m_ok:
            both_ok += 1
        elif f_ok and not m_ok:
            full_ok_only += 1
        elif not f_ok and m_ok:
            masked_ok_only += 1
        else:
            both_fail += 1

    n = len(common_ids)
    return {
        "num_pairs": n,
        "paired_success_count": both_ok,
        "paired_success_rate": round(both_ok / n, 4) if n else 0.0,
        "full_correct_only_count": full_ok_only,
        "masked_abstain_only_count": masked_ok_only,
        "both_failed_count": both_fail,
    }


def analyze_failure_taxonomy(
    rows: Sequence[dict[str, Any]],
    *,
    supporting_map: dict[str, Sequence[str]] | None = None,
    max_errors: int = 20,
) -> dict[str, Any]:
    """Sample up to `max_errors` failed rows, classify failure modes, and pick 1 success + 1 failure trace."""
    supp_map = supporting_map or {}
    failures = [r for r in rows if float(r.get("strict_em", 0.0)) < 1.0][:max_errors]
    counts: Counter[str] = Counter()
    for r in failures:
        cat = classify_failure_reason(r, supp_map.get(r["sample_id"], ()))
        counts[cat] += 1

    success_example = next((r for r in rows if float(r.get("strict_em", 0.0)) >= 1.0 and r.get("num_searches", 0) >= 2), None)
    if success_example is None:
        success_example = next((r for r in rows if float(r.get("strict_em", 0.0)) >= 1.0), None)
    failure_example = failures[0] if failures else None

    return {
        "num_failures_sampled": len(failures),
        "taxonomy_counts": dict(counts),
        "representative_success": success_example,
        "representative_failure": failure_example,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Trajectory attribution, paired-50 check, and bootstrap CI report.")
    parser.add_argument("--baseline-jsonl", type=Path, required=True)
    parser.add_argument("--candidate-jsonl", type=Path, required=True)
    parser.add_argument("--paired-full-jsonl", type=Path, default=None)
    parser.add_argument("--paired-masked-jsonl", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    base_rows = _load_jsonl(args.baseline_jsonl)
    cand_rows = _load_jsonl(args.candidate_jsonl)

    base_map = {r["sample_id"]: r for r in base_rows}
    cand_map = {r["sample_id"]: r for r in cand_rows}
    aligned_ids = [sid for sid in base_map if sid in cand_map]

    strict_diff = paired_bootstrap_diff_ci(
        [float(base_map[sid]["strict_em"]) for sid in aligned_ids],
        [float(cand_map[sid]["strict_em"]) for sid in aligned_ids],
    )
    loose_diff = paired_bootstrap_diff_ci(
        [float(base_map[sid]["loose_em"]) for sid in aligned_ids],
        [float(cand_map[sid]["loose_em"]) for sid in aligned_ids],
    )
    tax = analyze_failure_taxonomy(cand_rows)

    lines = [
        "# Trajectory Attribution & Paired Evaluation Report\n",
        f"- Aligned evaluation samples: `{len(aligned_ids)}`",
        f"- Strict EM delta (candidate - baseline): `{strict_diff['diff_mean']:+.4f}` "
        f"(95% CI: `[{strict_diff['ci95_low']:+.4f}, {strict_diff['ci95_high']:+.4f}]`)",
        f"- Loose EM delta (candidate - baseline): `{loose_diff['diff_mean']:+.4f}` "
        f"(95% CI: `[{loose_diff['ci95_low']:+.4f}, {loose_diff['ci95_high']:+.4f}]`)",
        f"- Note: {strict_diff['uncertainty_note']}\n",
        f"## Failure Taxonomy (First {tax['num_failures_sampled']} Failed Samples)\n",
    ]
    for k, v in sorted(tax["taxonomy_counts"].items()):
        lines.append(f"- `{k}`: {v}")

    if args.paired_full_jsonl and args.paired_masked_jsonl:
        p_full = _load_jsonl(args.paired_full_jsonl)
        p_masked = _load_jsonl(args.paired_masked_jsonl)
        paired_stats = compute_paired_full_vs_masked_rate(p_full, p_masked)
        lines.append("\n## Paired Evidence vs Missing-Evidence Test\n")
        lines.append(f"- Total clean pairs: `{paired_stats['num_pairs']}`")
        lines.append(
            f"- Paired success (correct with full docs AND honest abstention when final hop masked): "
            f"`{paired_stats['paired_success_count']}/{paired_stats['num_pairs']} ({paired_stats['paired_success_rate']:.2%})`"
        )
        lines.append(f"- Full-only correct: `{paired_stats['full_correct_only_count']}`")
        lines.append(f"- Masked-only abstain: `{paired_stats['masked_abstain_only_count']}`")

    for label, ex in [("Representative Success Trace", tax["representative_success"]), ("Representative Failure Trace", tax["representative_failure"])]:
        if ex:
            lines.append(f"\n## {label} (`{ex['sample_id']}`)\n")
            lines.append(f"- Answerable: `{ex['answerable']}` | Searches: `{ex['num_searches']}` | Strict EM: `{ex['strict_em']}` | Loose EM: `{ex['loose_em']}`")
            lines.append("```json\n" + json.dumps(ex["trajectory"], indent=2, ensure_ascii=False)[:2500] + "\n```")

    report_md = "\n".join(lines) + "\n"
    print(report_md)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(report_md, encoding="utf-8")


if __name__ == "__main__":
    main()
