"""Multi-turn interaction protocol parser and Environment Observation Loss Masking.

Supports two mainstream multi-turn trajectory representations used in Search-R1 / verl:
1. Tag-interleaved trajectories:
   Assistant generates `<think>...</think><search>query</search>`, environment appends
   `<information>...</information>`, terminating with `<think>...</think><answer>...</answer>`.
2. OpenAI / SGLang multi-turn chat message lists:
   `[{"role": "user", ...}, {"role": "assistant", "content": ..., "tool_calls": ...}, {"role": "tool", ...}]`.

Crucially, `build_char_and_token_loss_mask` guarantees that environment-injected observations
(`<information>...</information>` or `role == "tool"`) receive `loss_mask = 0`, preventing
policy gradient updates from fitting retrieved corpus text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Sequence

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

SYSTEM_PROMPT = (
    "You are a rigorous multi-hop research agent. Answer complex questions by reasoning step-by-step "
    "and calling the `search` tool whenever external facts are needed.\n\n"
    "Protocol rules:\n"
    "1. Every assistant turn MUST start with `<think>...</think>` explaining your reasoning.\n"
    "2. After `</think>`, do EXACTLY ONE of the following:\n"
    "   - Call the `search` tool with a concise entity-focused `query` to retrieve passages, OR\n"
    "   - Output `<answer>concise final answer</answer>` once evidence is sufficient.\n"
    f"3. If after searching, critical evidence is missing from the corpus and the question cannot be "
    f"verified, output `<answer>{ABSTAIN_TOKEN}</answer>`. Never fabricate unverified facts."
)

# Regex patterns for strict protocol validation
_TURN_SPLIT_RE = re.compile(r"(<information>.*?</information>)", flags=re.DOTALL)
_STRICT_SEARCH_CHUNK_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*(?P<searches>(?:<search>.*?</search>\s*)+)$",
    flags=re.DOTALL,
)
_STRICT_ANSWER_CHUNK_RE = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*$",
    flags=re.DOTALL,
)
_SEARCH_ITEM_RE = re.compile(r"<search>(.*?)</search>", flags=re.DOTALL)
_ANY_TAG_RE = re.compile(r"</?(?:think|search|answer|information)>")


@dataclass(frozen=True)
class AgentStep:
    """A single parsed assistant decision step within a multi-turn trajectory."""

    turn_index: int
    think: str
    action_type: str  # "search" | "answer"
    action_content: str
    observation: str | None = None
    retrieved_titles: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedTrajectory:
    """Structured result of parsing a multi-turn trajectory."""

    is_valid: bool
    error_reason: str | None = None
    steps: tuple[AgentStep, ...] = ()
    search_queries: tuple[str, ...] = ()
    final_answer: str | None = None
    is_abstention: bool = False
    terminated_properly: bool = False

    @property
    def num_search_turns(self) -> int:
        return len(self.search_queries)

    @property
    def total_assistant_turns(self) -> int:
        return len(self.steps)


@dataclass(frozen=True)
class MaskedSpan:
    """Text span annotated with whether policy gradient loss applies (`loss_mask` in {0, 1})."""

    text: str
    loss_mask: int  # 1 for assistant policy tokens, 0 for prompt / environment observation tokens
    role: str       # "prompt" | "assistant" | "observation"


def extract_titles_from_observation(obs_text: str) -> tuple[str, ...]:
    """Extract bracketed document titles like `[Doc 1] Title: Foo\n...` from observation blocks."""
    titles: list[str] = []
    for match in re.finditer(r"\[Doc\s*\d+\]\s*Title:\s*(.+)", obs_text):
        title = match.group(1).strip()
        if title:
            titles.append(title)
    return tuple(titles)


def _has_nested_tags(inner_text: str) -> bool:
    return bool(_ANY_TAG_RE.search(inner_text))


def _normalize_sglang_tool_tags(raw_text: str) -> str:
    """Normalize SGLang/Qwen2.5 native `<tool_call>` & `<tool_response>` blocks into canonical tags."""
    if "<tool_call>" not in raw_text and "<tool_response>" not in raw_text and "<|im_" not in raw_text:
        return raw_text

    text = re.sub(r"<\|im_start\|>(?:user|assistant|tool|system)\s*", "", raw_text)
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    # Strip bare role headers left when tokenizer.decode(..., skip_special_tokens=True) removes <|im_start|>/<|im_end|>
    text = re.sub(r"(?:^|\n)\s*user\s*\n\s*(?=<tool_response>)", "\n", text)
    text = re.sub(r"(?<=</tool_response>)\s*\n\s*assistant\s*(?:\n|$)", "\n", text)

    def _replace_tool_resp(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner.startswith("<information>") and inner.endswith("</information>"):
            return inner
        return f"<information>{inner}</information>"

    text = re.sub(r"<tool_response>(.*?)</tool_response>", _replace_tool_resp, text, flags=re.DOTALL)

    def _replace_tool_call(m: re.Match[str]) -> str:
        payload_str = m.group(1).strip()
        try:
            obj = json.loads(payload_str)
            if obj.get("name") == "search":
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                q = str(args.get("query", "")).strip()
                if q:
                    return f"<search>{q}</search>"
        except Exception:  # noqa: BLE001
            pass
        return m.group(0)

    text = re.sub(r"<tool_call>(.*?)</tool_call>", _replace_tool_call, text, flags=re.DOTALL)
    return text


def extract_executed_search_queries(response_text: str) -> tuple[str, ...]:
    """Extract all search queries from either canonical `<search>` or SGLang `<tool_call>` blocks."""
    norm = _normalize_sglang_tool_tags(response_text)
    return tuple(m.group(1).strip() for m in _SEARCH_ITEM_RE.finditer(norm) if m.group(1).strip())


def extract_all_observation_texts(response_text: str) -> tuple[str, ...]:
    """Extract all `<information>...</information>` observation blocks from raw or SGLang text."""
    norm = _normalize_sglang_tool_tags(response_text)
    return tuple(m.group(1) for m in _TURN_SPLIT_RE.finditer(norm))


def parse_interleaved_trajectory(response_text: str, max_search_turns: int = 5) -> ParsedTrajectory:
    """Strictly parse a tag-interleaved multi-turn completion string.

    Rejects:
    - Missing `<think>` blocks or prose outside protocol tags
    - Empty `<think>`, `<search>`, or `<answer>` payloads
    - Both `<search>` and `<answer>` emitted in the same assistant step
    - Nested/unbalanced protocol tags inside inner text
    - Trailing assistant output after `<answer>...</answer>`
    - Exceeding `max_search_turns` or failing to conclude with `<answer>`

    Always preserves any completed search `steps` / `search_queries` even when `is_valid=False`
    so downstream diagnostics accurately record `num_searches` and `answerable_zero_search_rate`.
    """
    if not response_text or not response_text.strip():
        return ParsedTrajectory(is_valid=False, error_reason="empty_response")

    response_text = _normalize_sglang_tool_tags(response_text)
    parts = _TURN_SPLIT_RE.split(response_text)
    steps: list[AgentStep] = []
    queries: list[str] = []
    idx = 0
    turn_idx = 0

    def _fail(reason: str) -> ParsedTrajectory:
        fallback_queries = tuple(queries) if queries else extract_executed_search_queries(response_text)
        return ParsedTrajectory(
            is_valid=False,
            error_reason=reason,
            steps=tuple(steps),
            search_queries=fallback_queries,
        )

    while idx < len(parts):
        assistant_chunk = parts[idx]
        if not assistant_chunk.strip():
            if idx == len(parts) - 1:
                break
            return _fail("unexpected_observation_without_step")

        ans_match = _STRICT_ANSWER_CHUNK_RE.match(assistant_chunk)
        if ans_match:
            think_body = ans_match.group("think").strip()
            if not think_body or _has_nested_tags(think_body):
                return _fail(f"invalid_think_at_turn_{turn_idx}")
            answer = ans_match.group("answer").strip()
            if not answer or _has_nested_tags(answer):
                return _fail(f"invalid_answer_at_turn_{turn_idx}")

            remaining = "".join(parts[idx + 1 :]).strip()
            if remaining:
                return _fail("trailing_content_after_answer")

            steps.append(
                AgentStep(
                    turn_index=turn_idx,
                    think=think_body,
                    action_type="answer",
                    action_content=answer,
                )
            )
            is_abstain = answer.strip().upper() == ABSTAIN_TOKEN
            return ParsedTrajectory(
                is_valid=True,
                steps=tuple(steps),
                search_queries=tuple(queries),
                final_answer=answer,
                is_abstention=is_abstain,
                terminated_properly=True,
            )

        search_match = _STRICT_SEARCH_CHUNK_RE.match(assistant_chunk)
        if not search_match:
            if re.match(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*\S+", assistant_chunk, flags=re.DOTALL):
                return _fail("trailing_content_after_answer")
            return _fail(f"malformed_step_at_turn_{turn_idx}")

        think_body = search_match.group("think").strip()
        if not think_body or _has_nested_tags(think_body):
            return _fail(f"invalid_think_at_turn_{turn_idx}")

        chunk_queries = [m.group(1).strip() for m in _SEARCH_ITEM_RE.finditer(search_match.group("searches"))]
        if not chunk_queries or any((not q or _has_nested_tags(q)) for q in chunk_queries):
            return _fail(f"invalid_search_query_at_turn_{turn_idx}")

        # Collect 1+ contiguous <information> blocks immediately following this assistant turn
        obs_blocks: list[str] = []
        scan = idx + 1
        while scan < len(parts):
            part = parts[scan]
            if not part.strip():
                scan += 1
                continue
            if part.startswith("<information>"):
                obs_blocks.append(part)
                scan += 1
            else:
                break

        if not obs_blocks:
            # Ensure executed queries aren't counted as answered without observation
            queries.extend(chunk_queries)
            return _fail("unterminated_search_without_answer")

        combined_obs = "\n".join(obs_blocks)
        obs_titles = extract_titles_from_observation(combined_obs)
        idx = scan

        queries.extend(chunk_queries)
        if len(queries) > max_search_turns:
            return _fail("exceeded_max_search_turns")

        steps.append(
            AgentStep(
                turn_index=turn_idx,
                think=think_body,
                action_type="search",
                action_content="; ".join(chunk_queries) if len(chunk_queries) > 1 else chunk_queries[0],
                observation=combined_obs,
                retrieved_titles=obs_titles,
            )
        )
        turn_idx += 1

    return _fail("missing_final_answer")


def parse_chat_messages_trajectory(
    messages: Sequence[dict[str, Any]],
    max_search_turns: int = 5,
) -> ParsedTrajectory:
    """Parse OpenAI / verl AgentLoop chat messages into the unified `ParsedTrajectory`."""
    steps: list[AgentStep] = []
    queries: list[str] = []
    turn_idx = 0
    i = 0
    n = len(messages)

    while i < n:
        msg = messages[i]
        role = msg.get("role", "")
        if role in ("system", "user"):
            i += 1
            continue

        if role != "assistant":
            return ParsedTrajectory(is_valid=False, error_reason=f"unexpected_role_{role}")

        content = (msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []

        if tool_calls:
            if len(tool_calls) != 1:
                return ParsedTrajectory(is_valid=False, error_reason="multiple_tool_calls_in_single_turn")
            tc = tool_calls[0]
            fn = tc.get("function", {})
            if fn.get("name") != "search":
                return ParsedTrajectory(is_valid=False, error_reason=f"unknown_tool_{fn.get('name')}")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                return ParsedTrajectory(is_valid=False, error_reason="invalid_tool_json_arguments")

            query = str(args.get("query", "")).strip()
            if not query:
                return ParsedTrajectory(is_valid=False, error_reason="empty_tool_query")

            think_match = re.match(r"^\s*<think>(.*?)</think>\s*$", content, flags=re.DOTALL)
            think_text = think_match.group(1).strip() if think_match else content
            if not think_text:
                return ParsedTrajectory(is_valid=False, error_reason=f"empty_think_before_tool_turn_{turn_idx}")

            if i + 1 >= n or messages[i + 1].get("role") != "tool":
                return ParsedTrajectory(is_valid=False, error_reason="missing_tool_observation_message")

            obs_content = str(messages[i + 1].get("content") or "")
            obs_titles = extract_titles_from_observation(obs_content)
            queries.append(query)
            if len(queries) > max_search_turns:
                return ParsedTrajectory(
                    is_valid=False,
                    error_reason="exceeded_max_search_turns",
                    steps=tuple(steps),
                    search_queries=tuple(queries),
                )

            steps.append(
                AgentStep(
                    turn_index=turn_idx,
                    think=think_text,
                    action_type="search",
                    action_content=query,
                    observation=obs_content,
                    retrieved_titles=obs_titles,
                )
            )
            turn_idx += 1
            i += 2
        else:
            # Must be final answer turn in `<think>...</think><answer>...</answer>` format
            parsed_single = parse_interleaved_trajectory(content, max_search_turns=max_search_turns)
            if not parsed_single.is_valid or parsed_single.num_search_turns > 0 or not parsed_single.final_answer:
                # If raw interleaved trajectory was passed inside one assistant message, accept it if final
                if parsed_single.is_valid and i == n - 1 and not steps:
                    return parsed_single
                return ParsedTrajectory(
                    is_valid=False,
                    error_reason=parsed_single.error_reason or "invalid_final_assistant_message",
                )

            if i != n - 1:
                return ParsedTrajectory(is_valid=False, error_reason="trailing_messages_after_final_answer")

            final_step = parsed_single.steps[0]
            steps.append(
                AgentStep(
                    turn_index=turn_idx,
                    think=final_step.think,
                    action_type="answer",
                    action_content=final_step.action_content,
                )
            )
            return ParsedTrajectory(
                is_valid=True,
                steps=tuple(steps),
                search_queries=tuple(queries),
                final_answer=parsed_single.final_answer,
                is_abstention=parsed_single.is_abstention,
                terminated_properly=True,
            )

    return ParsedTrajectory(is_valid=False, error_reason="missing_final_answer", steps=tuple(steps))


def split_interleaved_masked_spans(prompt_text: str, response_text: str) -> list[MaskedSpan]:
    """Decompose `prompt_text + response_text` into exact spans with `loss_mask` in {0, 1}.

    - `prompt_text` -> `loss_mask = 0` (`role="prompt"`)
    - Assistant turns (`<think>...</think><search>...</search>` or `<answer>...</answer>`) -> `loss_mask = 1`
    - Environment observations (`<information>...</information>`) -> `loss_mask = 0` (`role="observation"`)
    """
    spans: list[MaskedSpan] = []
    if prompt_text:
        spans.append(MaskedSpan(text=prompt_text, loss_mask=0, role="prompt"))

    for chunk in _TURN_SPLIT_RE.split(response_text):
        if not chunk:
            continue
        if chunk.startswith("<information>") and chunk.endswith("</information>"):
            spans.append(MaskedSpan(text=chunk, loss_mask=0, role="observation"))
        else:
            spans.append(MaskedSpan(text=chunk, loss_mask=1, role="assistant"))
    return spans


def build_token_loss_mask(
    prompt_text: str,
    response_text: str,
    tokenize_fn: Callable[[str], list[int]],
) -> tuple[list[int], list[int]]:
    """Segment-wise tokenization producing aligned `(token_ids, loss_mask)` sequences.

    Demonstrates the exact multi-turn RL token masking invariant:
    every environment observation token has `loss_mask == 0`, while every policy-generated
    decision token (`<think>`, `<search>`, `<answer>`) has `loss_mask == 1`.
    """
    spans = split_interleaved_masked_spans(prompt_text, response_text)
    all_token_ids: list[int] = []
    all_masks: list[int] = []
    for span in spans:
        ids = tokenize_fn(span.text)
        all_token_ids.extend(ids)
        all_masks.extend([span.loss_mask] * len(ids))
    return all_token_ids, all_masks
