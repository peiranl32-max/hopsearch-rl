"""Apples-to-apples comparison between Fixed Workflow RAG (`EchoMind` paradigm) and Multi-turn Agentic RL.

Implements 3 baseline execution paradigms over the exact same Retrieval Sandbox & evaluation splits:
1. `no_retrieval_cot`: Direct single-turn CoT (`0` retrieval calls).
2. `single_turn_rag`: Retrieve top-K once using raw question -> generate `<think>...<answer>...` (`1` call).
3. `fixed_rewrite_rag` (EchoMind-style static workflow): Upfront LLM query expansion into `M=3` subqueries
   -> parallel retrieval -> MD5/title deduplication -> single-pass answer generation (`3` calls always).
   *Key structural limitation*: Cannot discover unseen bridge entities (Hop-2 depends on reading Hop-1!).
4. `multiturn_agent`: Closed-loop sequential policy (`<think>` -> `<search>` -> `<information>` -> repeat
   until `<answer>`), adapting queries dynamically to intermediate observations.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Protocol, Sequence

from hopsearch_rl.data.schema import MultiHopExample
from hopsearch_rl.eval.diagnostics import TrajectoryEvalRecord, compute_behavioral_diagnostics
from hopsearch_rl.protocol import ABSTAIN_TOKEN, SYSTEM_PROMPT, parse_interleaved_trajectory
from hopsearch_rl.retrieval.index_engine import BM25Index, RetrievalHit, format_hits_as_observation


class TextGenerator(Protocol):
    """Minimal protocol wrap around any local/remote LLM completion client (SGLang / vLLM / OpenAI)."""

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str: ...


_SEARCH_OPEN_CLOSE_RE = re.compile(r"<search>(.*?)</search>", flags=re.DOTALL)


def run_single_turn_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    topk: int = 3,
) -> TrajectoryEvalRecord:
    """Retrieve once with the raw question and ask LLM to produce `<think>...</think><answer>...</answer>`."""
    hits = index.search(example.question, topk=topk, exclude_titles=example.withheld_titles)
    obs = format_hits_as_observation(hits)
    prompt = (
        f"Question: {example.question}\n\n"
        f"Retrieved Evidence:\n{obs}\n\n"
        f"Output `<think>reasoning</think><answer>final answer or {ABSTAIN_TOKEN}</answer>`."
    )
    ans_block = llm.generate(SYSTEM_PROMPT, prompt)
    # Represent as a 1-search interleaved trace so unified diagnostics measure recall & turns identically
    synthetic_trace = f"<think>Initial single-turn retrieval.</think><search>{example.question}</search>{obs}{ans_block}"
    return TrajectoryEvalRecord(
        sample_id=example.sample_id,
        question=example.question,
        response_text=synthetic_trace,
        gold_answers=example.answers,
        supporting_titles=example.supporting_titles,
        num_hops=example.num_hops,
        answerable=example.answerable,
        dataset_name=example.dataset_name,
    )


def run_fixed_rewrite_workflow_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    rewrite_fn: Callable[[str], list[str]] | None = None,
    topk_per_query: int = 2,
) -> TrajectoryEvalRecord:
    """EchoMind-style upfront 3-subquery rewrite -> parallel retrieve -> deduplicate -> answer."""
    if rewrite_fn is not None:
        subqueries = rewrite_fn(example.question)[:3]
    else:
        raw = llm.generate(
            "Generate 3 diverse search queries (one per line) to help answer the user's question.",
            example.question,
        )
        subqueries = [line.strip("- 123.") for line in raw.splitlines() if line.strip()][:3]
    if not subqueries:
        subqueries = [example.question]

    seen_ids: set[str] = set()
    trace_parts: list[str] = []
    merged_hits: list[RetrievalHit] = []

    for sq in subqueries:
        hits = index.search(sq, topk=topk_per_query, exclude_titles=example.withheld_titles)
        obs = format_hits_as_observation(hits)
        trace_parts.append(f"<think>Static workflow subquery.</think><search>{sq}</search>{obs}")
        for h in hits:
            if h.doc_id not in seen_ids:
                seen_ids.add(h.doc_id)
                merged_hits.append(h)

    combined_obs = format_hits_as_observation(merged_hits)
    ans_prompt = (
        f"Question: {example.question}\n\n"
        f"Deduplicated Evidence:\n{combined_obs}\n\n"
        f"Output `<think>reasoning</think><answer>final answer or {ABSTAIN_TOKEN}</answer>`."
    )
    final_turn = llm.generate(SYSTEM_PROMPT, ans_prompt)
    trace_parts.append(final_turn)

    return TrajectoryEvalRecord(
        sample_id=example.sample_id,
        question=example.question,
        response_text="".join(trace_parts),
        gold_answers=example.answers,
        supporting_titles=example.supporting_titles,
        num_hops=example.num_hops,
        answerable=example.answerable,
        dataset_name=example.dataset_name,
    )


def run_multiturn_agent_rollout(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    max_turns: int = 5,
    topk: int = 3,
) -> TrajectoryEvalRecord:
    """Closed-loop multi-turn rollout (`<think>` -> `<search>` -> `<information>` -> ... -> `<answer>`)."""
    accumulated = ""
    base_user = f"Question: {example.question}\n"

    for _ in range(max_turns + 1):
        user_input = base_user if not accumulated else f"{base_user}\nTrajectory so far:\n{accumulated}\nContinue next step:"
        step_out = llm.generate(SYSTEM_PROMPT, user_input, stop=["</search>", "</answer>"])
        step_out = step_out.strip()

        # Re-attach stop tag if stripped by inference client
        if "<search>" in step_out and not step_out.endswith("</search>"):
            step_out += "</search>"
        elif "<answer>" in step_out and not step_out.endswith("</answer>"):
            step_out += "</answer>"

        if "</answer>" in step_out:
            accumulated += step_out
            break

        m = _SEARCH_OPEN_CLOSE_RE.search(step_out)
        if not m:
            accumulated += step_out
            break

        query = m.group(1).strip()
        hits = index.search(query, topk=topk, exclude_titles=example.withheld_titles)
        obs = format_hits_as_observation(hits)
        accumulated += f"{step_out}{obs}"

    return TrajectoryEvalRecord(
        sample_id=example.sample_id,
        question=example.question,
        response_text=accumulated,
        gold_answers=example.answers,
        supporting_titles=example.supporting_titles,
        num_hops=example.num_hops,
        answerable=example.answerable,
        dataset_name=example.dataset_name,
    )
