"""End-to-end tests for Parquet export, `verl` compute_score, Workflow RAG vs Agentic RL, and diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq

from hopsearch_rl.data.dataset_builder import build_dataset_artifacts
from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.eval.diagnostics import (
    TrajectoryEvalRecord,
    compute_behavioral_diagnostics,
    compute_zero_variance_group_ratio,
)
from hopsearch_rl.eval.workflow_baselines import (
    run_fixed_rewrite_workflow_rag,
    run_multiturn_agent_rollout,
)
from hopsearch_rl.retrieval.index_engine import BM25Index
from hopsearch_rl.rewards.verl_reward import compute_score


class _BridgeAwareMockPolicy:
    """Simulates a trained multi-turn RL policy vs upfront static rewriter on bridge questions."""

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str:
        # Static upfront query rewrite (has NOT seen Doc 1 yet, so it cannot possibly know "Dr. Mira Vance"!)
        if "Generate 3 diverse search queries" in system_prompt:
            return (
                "Project Helios 2021 atmospheric lidar array\n"
                "Project Helios chief instrument architect\n"
                "atmospheric lidar array doctorate"
            )

        # Single-pass RAG synthesis prompt
        if "Deduplicated Evidence:" in user_prompt:
            if "Tartu Observatory" in user_prompt:
                return "<think>Found Tartu Observatory in evidence.</think><answer>Tartu Observatory</answer>"
            return "<think>Architect is Dr. Mira Vance, but her doctorate school is missing.</think><answer>INSUFFICIENT_EVIDENCE</answer>"

        # Multi-turn sequential agent policy
        if "Trajectory so far:" not in user_prompt:
            return "<think>First hop: find who was chief architect of 2021 Project Helios.</think><search>Project Helios 2021 atmospheric lidar architect</search>"
        if "Dr. Mira Vance" in user_prompt and "Tartu Observatory" not in user_prompt:
            return "<think>Hop 1 revealed Dr. Mira Vance! Now search her doctorate institution.</think><search>Dr. Mira Vance doctorate institution</search>"
        if "Tartu Observatory" in user_prompt:
            return "<think>Hop 2 confirmed Tartu Observatory.</think><answer>Tartu Observatory</answer>"
        return "<think>Fallback</think><answer>INSUFFICIENT_EVIDENCE</answer>"


def test_fixed_workflow_rag_vs_multiturn_agent_on_bridge_hop() -> None:
    passages, examples = build_mock_corpus_and_examples()
    index = BM25Index([p.to_dict() for p in passages])
    bridge_ex = next(e for e in examples if e.sample_id == "train_001")
    policy = _BridgeAwareMockPolicy()

    # Static 3-query workflow RAG spends 3 queries upfront, misses unseen Hop-2 entity "Dr. Mira Vance"
    wf_rec = run_fixed_rewrite_workflow_rag(bridge_ex, index, policy, topk_per_query=1)
    wf_diag = compute_behavioral_diagnostics([wf_rec])
    assert wf_diag["answerable_em"] == 0.0
    assert wf_diag["avg_search_turns"] == 3.0

    # Closed-loop multi-turn policy observes "Dr. Mira Vance" in Turn 1, queries her in Turn 2, gets EM=1.0 in 2 turns!
    agent_rec = run_multiturn_agent_rollout(bridge_ex, index, policy, max_turns=4, topk=1)
    agent_diag = compute_behavioral_diagnostics([agent_rec])
    assert agent_diag["answerable_em"] == 1.0
    assert agent_diag["avg_search_turns"] == 2.0
    assert agent_diag["supporting_doc_recall"] == 1.0


def test_search_recovery_rate_and_zero_variance_group_diagnostics() -> None:
    # Turn 1 hits distractor "Project Helios ( Solar Drone )", Turn 2 rewrites and recovers both gold docs!
    recovered_trace = (
        "<think>try helios</think><search>Project Helios prototype</search>"
        "<information>\n[Doc 1] Title: Project Helios ( Solar Drone )\n1999 UAV.\n</information>"
        "<think>Wrong Helios! Search 2021 lidar array.</think><search>Project Helios Atmospheric Array 2021</search>"
        "<information>\n[Doc 1] Title: Project Helios ( Atmospheric Array )\nArchitect Dr. Mira Vance.\n</information>"
        "<think>Now search Mira Vance.</think><search>Dr. Mira Vance doctorate</search>"
        "<information>\n[Doc 1] Title: Dr. Mira Vance\nTartu Observatory.\n</information>"
        "<think>Got it.</think><answer>Tartu Observatory</answer>"
    )
    rec = TrajectoryEvalRecord(
        sample_id="s1",
        question="q",
        response_text=recovered_trace,
        gold_answers=("Tartu Observatory",),
        supporting_titles=("Project Helios ( Atmospheric Array )", "Dr. Mira Vance"),
        num_hops=2,
        answerable=True,
    )
    diag = compute_behavioral_diagnostics([rec])
    assert diag["search_recovery_rate"] == 1.0
    assert diag["answerable_em"] == 1.0

    # Verify zero-variance group ratio helper (for GRPO vs DAPO logging)
    groups = [
        [0.0, 0.0, 0.0, 0.0],   # zero variance (all failed)
        [1.0, 1.0, 1.0, 1.0],   # zero variance (all succeeded)
        [0.0, 1.0, 0.85, 0.0],  # informative variance
    ]
    assert abs(compute_zero_variance_group_ratio(groups) - (2 / 3)) < 1e-4


def test_dataset_parquet_export_and_verl_compute_score_contract(tmp_path: Path) -> None:
    out_dir = tmp_path / "verl_export"
    manifest = build_dataset_artifacts(output_dir=out_dir, source="mock")
    assert manifest["corpus"]["num_passages"] >= 10

    train_table = pq.read_table(out_dir / "train.parquet")
    rows = train_table.to_pylist()
    assert len(rows) == 4
    first = rows[0]
    assert set(first.keys()) >= {"data_source", "prompt", "reward_model", "extra_info"}

    # Feed row directly into verl `compute_score` entrypoint
    valid_solution = (
        "<think>hop1</think><search>Project Helios 2021</search><information>obs1</information>"
        "<think>hop2</think><search>Dr. Mira Vance</search><information>obs2</information>"
        "<think>done</think><answer>Tartu Observatory</answer>"
    )
    res = compute_score(
        data_source=first["data_source"],
        solution_str=valid_solution,
        ground_truth=first["reward_model"]["ground_truth"],
        extra_info=first["extra_info"],
    )
    assert res["score"] == 1.0
    assert res["em"] == 1.0
    assert res["format_valid"] == 1.0
