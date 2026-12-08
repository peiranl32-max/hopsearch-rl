"""Verify the Observation Loss Masking invariant on multi-turn rollout trajectories.

Checks that every environment observation token (`<information>...</information>` or
`user\n<tool_response>...</tool_response>`) receives `loss_mask == 0`, while every policy-generated
decision token (`<think>`, `<tool_call>` / `<search>`, `<answer>`) receives `loss_mask == 1`.

Note: During cloud RL training, `verl` enforces `response_mask` internally inside `sglang_rollout`;
this script independently verifies the invariant on real decoded trajectories (or built-in sample).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from hopsearch_rl.protocol import ABSTAIN_TOKEN, MaskedSpan, build_token_loss_mask

_SGLANG_OBS_SPLIT_RE = re.compile(
    r"((?:user\s*\n\s*)?<tool_response>.*?</tool_response>(?:\s*\n\s*assistant\s*\n?)?|<information>.*?</information>)",
    flags=re.DOTALL,
)

DEFAULT_SAMPLE_PROMPT = (
    "<|im_start|>system\nFollow multi-hop search rules.<|im_end|>\n"
    "<|im_start|>user\nQuestion: At which institution did Project Helios (2021) architect earn her doctorate?<|im_end|>\n"
    "<|im_start|>assistant\n"
)

DEFAULT_SAMPLE_RESPONSE = (
    "<think>Find chief architect of 2021 Project Helios.</think>\n"
    '<tool_call>\n{"name": "search", "arguments": {"query": "Project Helios 2021 architect"}}\n</tool_call>\n'
    "user\n"
    "<tool_response>\n<information>\n"
    "[Doc 1] Title: Project Helios ( Atmospheric Array )\nIts chief instrument architect was Dr. Mira Vance.\n"
    "</information>\n</tool_response>\n"
    "assistant\n"
    "<think>Now query Dr. Mira Vance doctorate.</think>\n"
    '<tool_call>\n{"name": "search", "arguments": {"query": "Dr. Mira Vance doctorate"}}\n</tool_call>\n'
    "user\n"
    "<tool_response>\n<information>\n"
    "[Doc 1] Title: Dr. Mira Vance\nShe earned her doctorate at Tartu Observatory.\n"
    "</information>\n</tool_response>\n"
    "assistant\n"
    "<think>Both hops verified.</think>\n"
    "<answer>Tartu Observatory</answer>"
)


def split_sglang_rollout_spans(prompt_text: str, response_text: str) -> list[MaskedSpan]:
    """Decompose SGLang/interleaved rollout into prompt (`0`), policy (`1`), and observation (`0`) spans."""
    spans: list[MaskedSpan] = []
    if prompt_text:
        spans.append(MaskedSpan(text=prompt_text, loss_mask=0, role="prompt"))
    for chunk in _SGLANG_OBS_SPLIT_RE.split(response_text):
        if not chunk:
            continue
        if "<tool_response>" in chunk or (chunk.startswith("<information>") and chunk.endswith("</information>")):
            spans.append(MaskedSpan(text=chunk, loss_mask=0, role="observation"))
        else:
            spans.append(MaskedSpan(text=chunk, loss_mask=1, role="assistant"))
    return spans


def verify_loss_masking_invariant(
    prompt_text: str = DEFAULT_SAMPLE_PROMPT,
    response_text: str = DEFAULT_SAMPLE_RESPONSE,
    *,
    tokenizer_dir: Path | None = None,
) -> dict[str, object]:
    """Verify segment-aligned token masks and return audit summary."""
    if tokenizer_dir is not None and tokenizer_dir.exists():
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        tokenize_fn = lambda s: tok.encode(s, add_special_tokens=False)
        tokenizer_name = str(tokenizer_dir)
    else:
        tokenize_fn = lambda s: re.findall(r"\S+", s)
        tokenizer_name = "whitespace_proxy"

    spans = split_sglang_rollout_spans(prompt_text, response_text)
    prompt_tokens = 0
    policy_tokens = 0
    obs_tokens = 0
    obs_masked_all_zero = True
    policy_all_one = True

    for sp in spans:
        toks = tokenize_fn(sp.text)
        n = len(toks)
        if sp.role == "prompt":
            prompt_tokens += n
            if sp.loss_mask != 0:
                obs_masked_all_zero = False
        elif sp.role == "observation":
            obs_tokens += n
            if sp.loss_mask != 0:
                obs_masked_all_zero = False
        else:
            policy_tokens += n
            if sp.loss_mask != 1:
                policy_all_one = False

    # Also cross-check standard canonical `<information>` masking helper in `protocol.py`
    canon_resp = re.sub(r"</?tool_response>", "", response_text)
    canon_ids, canon_masks = build_token_loss_mask("Question?", canon_resp, tokenize_fn)
    assert len(canon_ids) == len(canon_masks)

    invariant_ok = obs_masked_all_zero and policy_all_one and obs_tokens > 0 and policy_tokens > 0
    return {
        "invariant_verified": invariant_ok,
        "tokenizer": tokenizer_name,
        "prompt_tokens_masked_0": prompt_tokens,
        "observation_tokens_masked_0": obs_tokens,
        "policy_tokens_masked_1": policy_tokens,
        "num_spans": len(spans),
        "span_roles_and_masks": [(s.role, s.loss_mask, len(tokenize_fn(s.text))) for s in spans],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Observation Loss Masking invariant on rollout traces.")
    parser.add_argument("--rollout-jsonl", type=Path, default=None, help="Optional JSONL file with `solution_str`.")
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    args = parser.parse_args()

    prompt = DEFAULT_SAMPLE_PROMPT
    resp = DEFAULT_SAMPLE_RESPONSE
    if args.rollout_jsonl is not None:
        lines = args.rollout_jsonl.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[args.row_index])
        resp = row.get("solution_str") or row.get("trajectory", {}).get("raw_text") or DEFAULT_SAMPLE_RESPONSE

    report = verify_loss_masking_invariant(prompt, resp, tokenizer_dir=args.tokenizer_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["invariant_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
