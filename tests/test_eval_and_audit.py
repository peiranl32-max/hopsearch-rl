"""Unit tests for query strip fix, loose extraction, 5-paradigm eval, bootstrap CIs, and leakage audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from hopsearch_rl.data.abstention_audit import (
    audit_abstention_leakage,
    build_paired_abstention_examples,
)
from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.data.schema import CorpusPassage, MultiHopExample
from hopsearch_rl.eval.diagnostics import (
    TrajectoryEvalRecord,
    build_per_sample_eval_row,
    compute_behavioral_diagnostics,
    paired_bootstrap_diff_ci,
)
from hopsearch_rl.eval.extraction import extract_answer_loose, strip_list_prefix
from hopsearch_rl.eval.run_eval import _OfflineDemoAgent, evaluate_paradigms
from hopsearch_rl.protocol import ABSTAIN_TOKEN
from hopsearch_rl.retrieval.index_engine import BM25Index


def test_strip_list_prefix_preserves_year_numbers() -> None:
    assert strip_list_prefix("2021 Project Helios") == "2021 Project Helios"
    assert strip_list_prefix("1. 2021 Project Helios") == "2021 Project Helios"
    assert strip_list_prefix("2) Project Helios (Solar)") == "Project Helios (Solar)"
    assert strip_list_prefix("- 1999 prototype UAV") == "1999 prototype UAV"
    assert strip_list_prefix("• VeloxDB release") == "VeloxDB release"


def test_loose_answer_extraction_cascade() -> None:
    # Rule 1: Valid or trailing <answer> block
    ans1, fail1 = extract_answer_loose("Intro prose <answer>Tartu Observatory</answer> extra words")
    assert (ans1, fail1) == ("Tartu Observatory", False)

    # Rule 2: Explicit Final Answer / Answer: prefix
    ans2, fail2 = extract_answer_loose("<think>Checking.</think>\nFinal Answer: VeloxDB.")
    assert (ans2, fail2) == ("VeloxDB", False)

    # Rule 3: Abstention semantic phrase
    ans3, fail3 = extract_answer_loose("There is insufficient information in the retrieved passages.")
    assert (ans3, fail3) == (ABSTAIN_TOKEN, False)

    # Rule 4: Single concise entity line
    ans4, fail4 = extract_answer_loose("Tartu Observatory")
    assert (ans4, fail4) == ("Tartu Observatory", False)

    # Failure: Long rambling paragraph with no answer tag or prefix
    long_ramble = " ".join(["word"] * 25)
    ans5, fail5 = extract_answer_loose(long_ramble)
    assert (ans5, fail5) == ("", True)


def test_unified_five_paradigms_per_sample_fields_and_dataset_abstention(tmp_path: Path) -> None:
    passages, examples = build_mock_corpus_and_examples()
    index = BM25Index([p.to_dict() for p in passages])
    agent = _OfflineDemoAgent()

    preds_dir = tmp_path / "preds"
    summary = evaluate_paradigms(
        examples,
        index,
        agent,
        ["direct_cot", "single_turn_rag", "fixed_rewrite_rag", "budget_matched_rag", "multiturn_agent"],
        topk=2,
        predictions_dir=preds_dir,
    )
    assert set(summary.keys()) == {
        "direct_cot",
        "single_turn_rag",
        "fixed_rewrite_rag",
        "budget_matched_rag",
        "multiturn_agent",
    }
    assert summary["direct_cot"]["answerable_zero_search_rate"] == 1.0
    assert summary["multiturn_agent"]["overall_strict_em"] == 1.0
    assert summary["multiturn_agent"]["abstention_f1"] == 1.0
    assert summary["multiturn_agent"]["avg_retrieved_tokens"] > 0

    # Verify all 17+ per-sample JSONL fields on written JSONL
    import json

    jsonl_lines = (preds_dir / "multiturn_agent.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == len(examples)
    row = json.loads(jsonl_lines[0])
    required_fields = {
        "sample_id",
        "dataset",
        "num_hops",
        "answerable",
        "withheld_titles",
        "trajectory",
        "num_searches",
        "retrieved_tokens",
        "retrieved_titles_per_turn",
        "format_valid",
        "strict_answer",
        "loose_answer",
        "extraction_failed",
        "strict_em",
        "loose_em",
        "strict_f1",
        "loose_f1",
        "should_abstain",
        "did_abstain_strict",
        "did_abstain_loose",
    }
    assert required_fields.issubset(set(row.keys()))


def test_native_chat_tools_multiturn_rollout_and_paired_bootstrap() -> None:
    """Verify native OpenAI `tools` chat execution path and paired bootstrap CI calculation."""

    class _NativeToolChatClient:
        def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str:
            return "<think>unused</think><answer>unused</answer>"

        def chat_with_tools(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> dict[str, Any]:
            assert len(tools) == 1 and tools[0]["function"]["name"] == "search"
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            if not tool_msgs:
                return {
                    "role": "assistant",
                    "content": "<think>First search Project Helios.</think>",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query": "Project Helios 2021"}'},
                        }
                    ],
                }
            if len(tool_msgs) == 1:
                return {
                    "role": "assistant",
                    "content": "<think>Now search Dr. Mira Vance.</think>",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query": "Dr. Mira Vance"}'},
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": "<think>Verified Tartu Observatory.</think><answer>Tartu Observatory</answer>",
            }

    passages, examples = build_mock_corpus_and_examples()
    index = BM25Index([p.to_dict() for p in passages])
    bridge_ex = next(e for e in examples if e.sample_id == "train_001")

    from hopsearch_rl.eval.workflow_baselines import run_multiturn_agent_rollout

    rec = run_multiturn_agent_rollout(bridge_ex, index, _NativeToolChatClient(), max_turns=5, topk=2)
    row = build_per_sample_eval_row(rec)
    assert row["format_valid"] is True
    assert row["strict_em"] == 1.0
    assert row["num_searches"] == 2
    assert isinstance(row["trajectory"], list)

    diff = paired_bootstrap_diff_ci([0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], n_resamples=500, seed=7)
    assert diff["diff_mean"] == 0.5
    assert diff["ci95_low"] >= 0.0
    assert "uncertainty_note" in diff


def test_abstention_leakage_audit_and_paired_50_builder() -> None:
    passages = [
        CorpusPassage("d1", "Doc A", "Entity X partnered with SecretEntity in 2020."),
        CorpusPassage("d2", "Doc B", "SecretEntity was founded by Alice Mercer."),
        CorpusPassage("d3", "Doc C", "Completely unrelated distractor about Alpha Beta."),
        CorpusPassage("d4", "Orpheus", "Orpheus uses Halcyon IR."),
        CorpusPassage("d5", "Halcyon IR", "Halcyon IR was designed by Kenji Takahashi."),
    ]
    ex_leaked = MultiHopExample(
        sample_id="leak_1",
        question="Who partnered with Entity X?",
        answers=("SecretEntity",),
        supporting_titles=("Doc A", "Doc B"),
        num_hops=2,
        answerable=False,
        withheld_titles=("Doc B",),
    )
    ex_binary = MultiHopExample(
        sample_id="yn_1",
        question="Were both founded in 2020?",
        answers=("yes",),
        supporting_titles=("Doc A", "Doc C"),
        num_hops=2,
        answerable=False,
        withheld_titles=("Doc C",),
    )
    ex_clean = MultiHopExample(
        sample_id="clean_1",
        question="Who designed the IR used by Orpheus?",
        answers=("Kenji Takahashi",),
        supporting_titles=("Orpheus", "Halcyon IR"),
        num_hops=2,
        answerable=False,
        withheld_titles=("Halcyon IR",),
    )

    cleaned, report = audit_abstention_leakage([ex_leaked, ex_binary, ex_clean], passages, action="exclude")
    assert [e.sample_id for e in cleaned] == ["clean_1"]
    assert report["leaked_count"] == 1
    assert report["binary_yes_no_count"] == 1
    assert report["clean_unanswerable_kept"] == 1

    # Also test paired twin builder
    clean_answerable = MultiHopExample(
        sample_id="orig_1",
        question="Who designed the IR used by Orpheus?",
        answers=("Kenji Takahashi",),
        supporting_titles=("Orpheus", "Halcyon IR"),
        num_hops=2,
        answerable=True,
    )
    full_twins, masked_twins = build_paired_abstention_examples([clean_answerable], passages, n_pairs=10)
    assert len(full_twins) == 1 and len(masked_twins) == 1
    assert full_twins[0].sample_id == masked_twins[0].sample_id
    assert full_twins[0].answerable is True and masked_twins[0].answerable is False
    assert masked_twins[0].withheld_titles == ("Halcyon IR",)
