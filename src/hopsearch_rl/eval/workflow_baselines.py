"""Unified baseline vs multi-turn agentic RL evaluators sharing identical retrieval limits & schemas.

All retrieval paradigms enforce unified budgets (`topk=3`, `max_doc_chars=1200`, `max_context_chars=12000`):
1. `direct_cot`: Zero retrieval (`0` searches).
2. `single_turn_rag`: One search with raw question (`1` search, top-3).
3. `fixed_rewrite_rag`: Static upfront rewrite into 3 subqueries (`3` searches, top-3 each, deduplicated).
4. `budget_matched_rag`: Static upfront retrieval matching the 5-turn total retrieval budget (`5` queries, top-3 each).
5. `multiturn_agent`: Closed-loop sequential policy (`<= 5` searches). Uses OpenAI `tools` chat completions
   when the client supports `chat_with_tools(...)` (identical to `verl + SGLang` training!), with clean
   fallback to prompt-based interleaved generation for offline/mock testing.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol, Sequence

from hopsearch_rl.data.schema import MultiHopExample
from hopsearch_rl.eval.diagnostics import TrajectoryEvalRecord, estimate_token_count
from hopsearch_rl.eval.extraction import strip_list_prefix
from hopsearch_rl.protocol import ABSTAIN_TOKEN, SYSTEM_PROMPT
from hopsearch_rl.retrieval.index_engine import BM25Index, RetrievalHit

SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Query the knowledge corpus to retrieve top-K relevant passages for multi-hop reasoning.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise entity-focused search query for the current reasoning hop.",
                }
            },
            "required": ["query"],
        },
    },
}

_SEARCH_OPEN_CLOSE_RE = re.compile(r"<search>(.*?)</search>", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", flags=re.DOTALL)


class TextGenerator(Protocol):
    """Minimal protocol wrapping any local/remote LLM client."""

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str: ...


def truncate_passage_text(text: str, max_doc_chars: int = 1200) -> str:
    if max_doc_chars > 0 and len(text) > max_doc_chars:
        return text[: max_doc_chars - 3].rstrip() + "..."
    return text


def format_bounded_observation(
    hits: Sequence[RetrievalHit],
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> str:
    """Format hits into `<information>...</information>` respecting unified per-doc & context char caps."""
    if not hits:
        return "<information>No relevant documents found.</information>"
    lines: list[str] = ["<information>"]
    used = len("<information>\n</information>")
    for idx, hit in enumerate(hits, start=1):
        body = truncate_passage_text(hit.text, max_doc_chars=max_doc_chars)
        entry = f"[Doc {idx}] Title: {hit.title}\n{body}"
        if max_context_chars > 0 and used + len(entry) + 1 > max_context_chars and idx > 1:
            break
        lines.append(entry)
        used += len(entry) + 1
    lines.append("</information>")
    return "\n".join(lines)


def _cap_context_text(obs: str, max_context_chars: int) -> str:
    if max_context_chars <= 0 or len(obs) <= max_context_chars:
        return obs
    return obs[: max_context_chars - 20].rstrip() + "\n</information>"


def run_direct_cot(
    example: MultiHopExample,
    llm: TextGenerator,
) -> TrajectoryEvalRecord:
    """Zero-retrieval baseline (`0` searches) measuring pure parametric knowledge."""
    prompt = (
        f"Question: {example.question}\n\n"
        "You have NO search tool in this mode. Answer directly from reasoning alone.\n"
        f"Output `<think>reasoning</think><answer>concise final answer or {ABSTAIN_TOKEN}</answer>`."
    )
    reply = llm.generate(SYSTEM_PROMPT, prompt).strip()
    return TrajectoryEvalRecord(
        sample_id=example.sample_id,
        question=example.question,
        response_text=reply,
        gold_answers=example.answers,
        supporting_titles=example.supporting_titles,
        num_hops=example.num_hops,
        answerable=example.answerable,
        dataset_name=example.dataset_name,
        withheld_titles=example.withheld_titles,
        retrieved_tokens=0,
        retrieved_titles_per_turn=(),
    )


def run_single_turn_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Retrieve once with the raw question (`topk` docs) and synthesize `<think>...<answer>...`."""
    hits = index.search(example.question, topk=topk, exclude_titles=example.withheld_titles)
    obs = format_bounded_observation(hits, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars)
    prompt = (
        f"Question: {example.question}\n\n"
        f"Retrieved Evidence:\n{obs}\n\n"
        f"Output `<think>reasoning</think><answer>final answer or {ABSTAIN_TOKEN}</answer>`."
    )
    ans_block = llm.generate(SYSTEM_PROMPT, prompt).strip()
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
        withheld_titles=example.withheld_titles,
        retrieved_tokens=estimate_token_count(obs),
        retrieved_titles_per_turn=(tuple(h.title for h in hits),),
    )


def _run_static_multi_query_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    num_queries: int,
    rewrite_fn: Callable[[str], list[str]] | None = None,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Shared static multi-query retrieval -> deduplication -> bounded context synthesis helper."""
    if rewrite_fn is not None:
        subqueries = [strip_list_prefix(q) for q in rewrite_fn(example.question) if strip_list_prefix(q)][:num_queries]
    else:
        raw = llm.generate(
            f"Generate {num_queries} diverse search queries (one per line, no explanations) "
            "to gather evidence for the user's question.",
            example.question,
        )
        subqueries = [strip_list_prefix(ln) for ln in raw.splitlines() if strip_list_prefix(ln)][:num_queries]

    if not subqueries:
        subqueries = [example.question]

    seen_ids: set[str] = set()
    trace_parts: list[str] = []
    merged_hits: list[RetrievalHit] = []
    titles_per_turn: list[tuple[str, ...]] = []
    total_obs_tokens = 0

    for sq in subqueries:
        hits = index.search(sq, topk=topk, exclude_titles=example.withheld_titles)
        obs = format_bounded_observation(hits, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars)
        total_obs_tokens += estimate_token_count(obs)
        titles_per_turn.append(tuple(h.title for h in hits))
        trace_parts.append(f"<think>Static workflow subquery.</think><search>{sq}</search>{obs}")
        for h in hits:
            if h.doc_id not in seen_ids:
                seen_ids.add(h.doc_id)
                merged_hits.append(h)

    combined_obs = _cap_context_text(
        format_bounded_observation(merged_hits, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars),
        max_context_chars=max_context_chars,
    )
    ans_prompt = (
        f"Question: {example.question}\n\n"
        f"Deduplicated Evidence:\n{combined_obs}\n\n"
        f"Output `<think>reasoning</think><answer>final answer or {ABSTAIN_TOKEN}</answer>`."
    )
    final_turn = llm.generate(SYSTEM_PROMPT, ans_prompt).strip()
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
        withheld_titles=example.withheld_titles,
        retrieved_tokens=total_obs_tokens,
        retrieved_titles_per_turn=tuple(titles_per_turn),
    )


def run_fixed_rewrite_workflow_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    rewrite_fn: Callable[[str], list[str]] | None = None,
    topk: int = 3,
    topk_per_query: int | None = None,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Static upfront 3-subquery rewrite -> parallel retrieve -> deduplicate -> answer."""
    effective_topk = topk_per_query if topk_per_query is not None else topk
    return _run_static_multi_query_rag(
        example,
        index,
        llm,
        num_queries=3,
        rewrite_fn=rewrite_fn,
        topk=effective_topk,
        max_doc_chars=max_doc_chars,
        max_context_chars=max_context_chars,
    )


def run_budget_matched_rag(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator,
    rewrite_fn: Callable[[str], list[str]] | None = None,
    max_queries: int = 5,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Budget-matched static RAG: up to `5` static subqueries (`5 * topk = 15` max passages)."""
    return _run_static_multi_query_rag(
        example,
        index,
        llm,
        num_queries=max_queries,
        rewrite_fn=rewrite_fn,
        topk=topk,
        max_doc_chars=max_doc_chars,
        max_context_chars=max_context_chars,
    )


def _extract_queries_from_text_step(step_out: str) -> list[str]:
    queries = [m.group(1).strip() for m in _SEARCH_OPEN_CLOSE_RE.finditer(step_out) if m.group(1).strip()]
    if queries:
        return queries
    for m in _TOOL_CALL_RE.finditer(step_out):
        try:
            obj = json.loads(m.group(1).strip())
            if obj.get("name") == "search":
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                q = str(args.get("query", "")).strip()
                if q:
                    queries.append(q)
        except Exception:  # noqa: BLE001
            continue
    return queries


def _run_native_chat_tools_rollout(
    example: MultiHopExample,
    index: BM25Index,
    llm: Any,
    max_turns: int = 5,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Execute closed-loop rollout via OpenAI `tools` chat API (matching `verl + SGLang` training)."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {example.question}"},
    ]
    trace_parts: list[str] = []
    structured_turns: list[dict[str, Any]] = []
    titles_per_turn: list[tuple[str, ...]] = []
    total_obs_tokens = 0
    total_searches = 0

    for _ in range(max_turns + 1):
        try:
            msg = llm.chat_with_tools(messages, tools=[SEARCH_TOOL_SCHEMA])
        except Exception as exc:  # noqa: BLE001
            structured_turns.append({"role": "error", "content": str(exc)})
            break
        content = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        messages.append(msg)

        if tool_calls:
            structured_turns.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            if content:
                trace_parts.append(content)

            for tc in tool_calls:
                fn = tc.get("function", {})
                if fn.get("name") != "search":
                    obs = f"<information>Unknown tool {fn.get('name')}.</information>"
                    titles: tuple[str, ...] = ()
                else:
                    raw_args = fn.get("arguments", "{}")
                    q = ""
                    try:
                        args: Any = raw_args
                        for _ in range(4):
                            if isinstance(args, str):
                                args = json.loads(args)
                            else:
                                break
                        if isinstance(args, dict):
                            q = str(args.get("query", "")).strip()
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                    except Exception:  # noqa: BLE001
                        m_q = re.search(r'"query"\s*:\s*"([^"]+)"', str(raw_args))
                        if m_q:
                            q = m_q.group(1).strip()
                    if not q or total_searches >= max_turns:
                        obs = "<information>Search rejected or max turns reached.</information>"
                        titles = ()
                    else:
                        total_searches += 1
                        hits = index.search(q, topk=topk, exclude_titles=example.withheld_titles)
                        obs = format_bounded_observation(
                            hits, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars
                        )
                        titles = tuple(h.title for h in hits)
                        trace_parts.append(f"<search>{q}</search>{obs}")
                        titles_per_turn.append(titles)
                        total_obs_tokens += estimate_token_count(obs)

                tool_msg = {"role": "tool", "tool_call_id": tc.get("id", f"call_{total_searches}"), "content": obs}
                messages.append(tool_msg)
                structured_turns.append(tool_msg)
        else:
            # Handle raw `<tool_call>` fallback if server didn't populate structured `tool_calls`
            inline_queries = _extract_queries_from_text_step(content) if "</answer>" not in content else []
            if inline_queries and total_searches < max_turns:
                structured_turns.append({"role": "assistant", "content": content})
                think_only = re.sub(r"<(?:search|tool_call)>.*?</(?:search|tool_call)>", "", content, flags=re.DOTALL).strip()
                if think_only:
                    trace_parts.append(think_only)
                for q in inline_queries:
                    if total_searches >= max_turns:
                        break
                    total_searches += 1
                    hits = index.search(q, topk=topk, exclude_titles=example.withheld_titles)
                    obs = format_bounded_observation(
                        hits, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars
                    )
                    titles_per_turn.append(tuple(h.title for h in hits))
                    total_obs_tokens += estimate_token_count(obs)
                    trace_parts.append(f"<search>{q}</search>{obs}")
                    user_obs_msg = {"role": "user", "content": f"<tool_response>\n{obs}\n</tool_response>"}
                    messages.append(user_obs_msg)
                    structured_turns.append(user_obs_msg)
                continue

            structured_turns.append({"role": "assistant", "content": content})
            trace_parts.append(content)
            break

    return TrajectoryEvalRecord(
        sample_id=example.sample_id,
        question=example.question,
        response_text="".join(trace_parts),
        gold_answers=example.answers,
        supporting_titles=example.supporting_titles,
        num_hops=example.num_hops,
        answerable=example.answerable,
        dataset_name=example.dataset_name,
        withheld_titles=example.withheld_titles,
        retrieved_tokens=total_obs_tokens,
        retrieved_titles_per_turn=tuple(titles_per_turn),
        structured_trajectory=tuple(structured_turns),
    )


def run_multiturn_agent_rollout(
    example: MultiHopExample,
    index: BM25Index,
    llm: TextGenerator | Any,
    max_turns: int = 5,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
) -> TrajectoryEvalRecord:
    """Closed-loop multi-turn rollout (uses native chat `tools` when supported by `llm`)."""
    if hasattr(llm, "chat_with_tools") and callable(getattr(llm, "chat_with_tools")):
        return _run_native_chat_tools_rollout(
            example,
            index,
            llm,
            max_turns=max_turns,
            topk=topk,
            max_doc_chars=max_doc_chars,
            max_context_chars=max_context_chars,
        )

    accumulated = ""
    base_user = f"Question: {example.question}\n"
    titles_per_turn: list[tuple[str, ...]] = []
    total_obs_tokens = 0
    used_chars = 0

    for _ in range(max_turns + 1):
        user_input = (
            base_user
            if not accumulated
            else f"{base_user}\nTrajectory so far:\n{accumulated}\nContinue next step:"
        )
        step_out = llm.generate(SYSTEM_PROMPT, user_input, stop=["</search>", "</answer>"]).strip()

        if "<search>" in step_out and not step_out.endswith("</search>"):
            step_out += "</search>"
        elif "<answer>" in step_out and not step_out.endswith("</answer>"):
            step_out += "</answer>"

        if "</answer>" in step_out:
            accumulated += step_out
            break

        queries = _extract_queries_from_text_step(step_out)
        if not queries:
            accumulated += step_out
            break

        q = queries[0]
        hits = index.search(q, topk=topk, exclude_titles=example.withheld_titles)
        remaining_budget = max(800, max_context_chars - used_chars) if max_context_chars > 0 else 0
        obs = format_bounded_observation(hits, max_doc_chars=max_doc_chars, max_context_chars=remaining_budget)
        used_chars += len(obs)
        total_obs_tokens += estimate_token_count(obs)
        titles_per_turn.append(tuple(h.title for h in hits))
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
        withheld_titles=example.withheld_titles,
        retrieved_tokens=total_obs_tokens,
        retrieved_titles_per_turn=tuple(titles_per_turn),
    )
