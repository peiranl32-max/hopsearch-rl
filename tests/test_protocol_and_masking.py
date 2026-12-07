"""Unit tests for strict multi-turn protocol parsing and Environment Observation Loss Masking."""

from __future__ import annotations

from hopsearch_rl.protocol import (
    ABSTAIN_TOKEN,
    build_token_loss_mask,
    parse_chat_messages_trajectory,
    parse_interleaved_trajectory,
    split_interleaved_masked_spans,
)


def test_valid_two_hop_interleaved_trajectory() -> None:
    traj = (
        "<think>First, identify the architect of Project Helios (2021).</think>"
        "<search>Project Helios 2021 atmospheric lidar architect</search>"
        "<information>\n[Doc 1] Title: Project Helios ( Atmospheric Array )\nIts architect was Dr. Mira Vance.\n</information>"
        "<think>Now check where Dr. Mira Vance earned her doctorate.</think>"
        "<search>Dr. Mira Vance doctorate institution</search>"
        "<information>\n[Doc 1] Title: Dr. Mira Vance\nEarned doctorate at Tartu Observatory.\n</information>"
        "<think>Both hops verified.</think>"
        "<answer>Tartu Observatory</answer>"
    )
    parsed = parse_interleaved_trajectory(traj, max_search_turns=5)
    assert parsed.is_valid is True
    assert parsed.terminated_properly is True
    assert parsed.num_search_turns == 2
    assert parsed.total_assistant_turns == 3
    assert parsed.final_answer == "Tartu Observatory"
    assert parsed.is_abstention is False
    assert parsed.steps[0].retrieved_titles == ("Project Helios ( Atmospheric Array )",)
    assert parsed.steps[1].retrieved_titles == ("Dr. Mira Vance",)


def test_protocol_rejects_malformed_and_cheating_outputs() -> None:
    # 1. Missing <think> tag
    p1 = parse_interleaved_trajectory("<answer>Tartu Observatory</answer>")
    assert p1.is_valid is False

    # 2. Trailing garbage after <answer>
    p2 = parse_interleaved_trajectory("<think>ok</think><answer>Tartu</answer><search>extra</search>")
    assert p2.is_valid is False
    assert p2.error_reason == "trailing_content_after_answer"

    # 3. Unterminated <search> without observation or final answer
    p3 = parse_interleaved_trajectory("<think>searching</think><search>Mira Vance</search>")
    assert p3.is_valid is False
    assert p3.error_reason == "unterminated_search_without_answer"

    # 4. Exceeding max_search_turns
    loop_traj = (
        "<think>t1</think><search>q1</search><information>obs1</information>"
        "<think>t2</think><search>q2</search><information>obs2</information>"
        "<think>t3</think><search>q3</search><information>obs3</information>"
        "<think>t4</think><answer>done</answer>"
    )
    p4 = parse_interleaved_trajectory(loop_traj, max_search_turns=2)
    assert p4.is_valid is False
    assert p4.error_reason == "exceeded_max_search_turns"


def test_observation_loss_masking_strictly_zeros_environment_tokens() -> None:
    prompt = "System: Follow rules.\nUser: Question?"
    response = (
        "<think>step 1</think><search>query one</search>"
        "<information>[Doc 1] Title: Foo\nExternal corpus text must never get gradient!</information>"
        "<think>step 2</think><answer>Bar</answer>"
    )

    spans = split_interleaved_masked_spans(prompt, response)
    assert [s.role for s in spans] == ["prompt", "assistant", "observation", "assistant"]
    assert [s.loss_mask for s in spans] == [0, 1, 0, 1]

    # Whitespace word tokenizer check
    tokens, masks = build_token_loss_mask(prompt, response, lambda txt: [ hash(w) % 10000 for w in txt.split() ])
    assert len(tokens) == len(masks)
    assert sum(masks) > 0

    # Verify observation span contributed purely zeros
    obs_span = spans[2]
    assert "External corpus text" in obs_span.text
    assert obs_span.loss_mask == 0


def test_parse_openai_chat_messages_trajectory() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Question?"},
        {
            "role": "assistant",
            "content": "<think>Need to search first.</think>",
            "tool_calls": [{"function": {"name": "search", "arguments": '{"query": "Orpheus Compiler"}'}}],
        },
        {
            "role": "tool",
            "content": "<information>\n[Doc 1] Title: Orpheus Compiler\nUses Halcyon IR.\n</information>",
        },
        {
            "role": "assistant",
            "content": f"<think>Halcyon IR doc is missing.</think><answer>{ABSTAIN_TOKEN}</answer>",
        },
    ]
    parsed = parse_chat_messages_trajectory(messages)
    assert parsed.is_valid is True
    assert parsed.num_search_turns == 1
    assert parsed.is_abstention is True
    assert parsed.final_answer == ABSTAIN_TOKEN


def test_parse_sglang_qwen_decoded_tool_call_trajectory() -> None:
    sglang_decoded = (
        "<think>Find the architect of Project Helios 2021.</think>\n"
        '<tool_call>\n{"name": "search", "arguments": {"query": "Project Helios 2021"}}\n</tool_call>\n'
        "user\n"
        "<tool_response>\n<information>\n[Doc 1] Title: Project Helios ( Atmospheric Array )\nArchitect Dr. Mira Vance.\n</information>\n</tool_response>\n"
        "assistant\n"
        "<think>Now answer.</think>\n"
        "<answer>Dr. Mira Vance</answer>"
    )
    parsed = parse_interleaved_trajectory(sglang_decoded)
    assert parsed.is_valid is True
    assert parsed.num_search_turns == 1
    assert parsed.search_queries == ("Project Helios 2021",)
    assert parsed.final_answer == "Dr. Mira Vance"
