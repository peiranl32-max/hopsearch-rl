"""Pre-registered deterministic answer extraction and query-line cleanup utilities."""

from __future__ import annotations

import re

from hopsearch_rl.protocol import ABSTAIN_TOKEN, parse_interleaved_trajectory

_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_THINK_OR_OBS_RE = re.compile(
    r"<(?:think|information|tool_response|tool_call)>.*?</(?:think|information|tool_response|tool_call)>",
    flags=re.DOTALL,
)
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)
_EXPLICIT_PREFIX_RE = re.compile(
    r"(?:final answer|therefore,?\s*the answer is|so the answer is|the answer is|answer)\s*[:：]\s*(.+)",
    flags=re.IGNORECASE,
)
_ABSTAIN_PHRASE_RE = re.compile(
    r"(?:"
    + re.escape(ABSTAIN_TOKEN)
    + r"|cannot be determined from the (?:provided|retrieved)"
    + r"|insufficient (?:evidence|information)"
    + r"|not mentioned in the (?:provided|retrieved)"
    + r"|does not provide enough information"
    + r")",
    flags=re.IGNORECASE,
)


def strip_list_prefix(line: str) -> str:
    """Remove only leading Markdown/numbered list markers (`- `, `* `, `1. `, `2) `) without touching numbers like `2021`."""
    return _LIST_PREFIX_RE.sub("", line).strip()


def _clean_extracted_span(text: str) -> str:
    s = text.strip()
    s = s.splitlines()[0].strip() if s else ""
    s = s.strip("\"'`*_")
    if s.endswith(".") and s.count(".") == 1 and len(s.split()) <= 12:
        s = s[:-1].strip()
    return s


def extract_answer_loose(raw_text: str, max_search_turns: int = 5) -> tuple[str, bool]:
    """Apply the pre-registered 4-step deterministic loose extraction cascade.

    Returns:
        `(extracted_answer, extraction_failed)`: `extraction_failed=True` if none of the
        four deterministic rules matched.
    """
    if not raw_text or not raw_text.strip():
        return "", True

    # Prefer strict parse when valid
    strict_parsed = parse_interleaved_trajectory(raw_text, max_search_turns=max_search_turns)
    if strict_parsed.is_valid and strict_parsed.final_answer is not None:
        return strict_parsed.final_answer.strip(), False

    # Rule 1: Last non-empty <answer>...</answer> block anywhere in output
    ans_matches = [m.group(1).strip() for m in _ANSWER_TAG_RE.finditer(raw_text) if m.group(1).strip()]
    if ans_matches:
        return _clean_extracted_span(ans_matches[-1]), False

    # Strip reasoning, retrieved evidence, and tool blocks before inspecting surface prose
    cleaned = _THINK_OR_OBS_RE.sub("\n", raw_text)
    cleaned = re.sub(r"</?(?:think|search|answer|information|tool_call|tool_response)>", "", cleaned)
    cleaned = re.sub(r"<\|im_start\|>(?:user|assistant|tool|system)\s*", "", cleaned)
    cleaned = cleaned.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if not cleaned:
        return "", True

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    # Rule 2: Explicit answer prefix searching bottom-up
    for line in reversed(lines):
        m = _EXPLICIT_PREFIX_RE.search(line)
        if m:
            candidate = _clean_extracted_span(m.group(1))
            if candidate:
                if _ABSTAIN_PHRASE_RE.search(candidate):
                    return ABSTAIN_TOKEN, False
                return candidate, False

    # Rule 3: Explicit abstention statement
    if _ABSTAIN_PHRASE_RE.search(cleaned):
        return ABSTAIN_TOKEN, False

    # Rule 4: Single concise standalone line (<= 12 words, no unfinished action prose)
    if len(lines) == 1:
        cand = _clean_extracted_span(lines[0])
        words = cand.split()
        if 1 <= len(words) <= 12 and not cand.endswith("?"):
            return cand, False

    return "", True
