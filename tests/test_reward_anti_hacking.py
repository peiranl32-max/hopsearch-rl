"""Unit tests verifying anti-reward-hacking guarantees in the gated reward engine."""

from __future__ import annotations

from hopsearch_rl.protocol import ABSTAIN_TOKEN
from hopsearch_rl.rewards.reward_engine import RewardConfig, compute_trajectory_reward


def test_empty_shell_or_bad_format_never_gets_positive_reward() -> None:
    bad = "<think></think><answer>Tartu Observatory</answer>"
    rb = compute_trajectory_reward(bad, ["Tartu Observatory"])
    assert rb.format_valid is False
    assert rb.total_reward == -1.0

    # Valid format but completely wrong answer gets strictly 0.0 (zero format bonus!)
    wrong = "<think>Guessing randomly.</think><answer>Oxford University</answer>"
    rb_wrong = compute_trajectory_reward(wrong, ["Tartu Observatory"])
    assert rb_wrong.format_valid is True
    assert rb_wrong.total_reward == 0.0


def test_gated_step_penalty_prevents_search_collapse_unlike_naive_mode() -> None:
    zero_search_wrong = "<think>I will just guess without searching.</think><answer>Wrong Place</answer>"
    three_search_wrong = (
        "<think>hop 1</think><search>Project Helios</search><information>obs1</information>"
        "<think>hop 2</think><search>Mira Vance</search><information>obs2</information>"
        "<think>hop 3</think><search>Tartu</search><information>obs3</information>"
        "<think>try answer</think><answer>Wrong Place</answer>"
    )

    # Under naive_step_penalty, 0-search guessing beats 3-search exploration (0.0 > -0.15) -> Search Collapse!
    naive_cfg = RewardConfig(mode="naive_step_penalty", step_penalty=0.05)
    r_naive_guess = compute_trajectory_reward(zero_search_wrong, ["Tartu Observatory"], min_hops=2, config=naive_cfg)
    r_naive_explore = compute_trajectory_reward(three_search_wrong, ["Tartu Observatory"], min_hops=2, config=naive_cfg)
    assert r_naive_guess.total_reward > r_naive_explore.total_reward

    # Under proposed gated_anti_hacking, distinct failed explorations are NOT penalized below 0-search guessing
    gated_cfg = RewardConfig(mode="gated_anti_hacking", step_penalty=0.05)
    r_gated_guess = compute_trajectory_reward(zero_search_wrong, ["Tartu Observatory"], min_hops=2, config=gated_cfg)
    r_gated_explore = compute_trajectory_reward(three_search_wrong, ["Tartu Observatory"], min_hops=2, config=gated_cfg)
    assert r_gated_explore.total_reward == r_gated_guess.total_reward == 0.0

    # Yet once the model answers CORRECTLY, concise 2-hop beats redundant 4-hop!
    two_hop_correct = (
        "<think>h1</think><search>Project Helios</search><information>obs1</information>"
        "<think>h2</think><search>Mira Vance</search><information>obs2</information>"
        "<think>ok</think><answer>Tartu Observatory</answer>"
    )
    four_hop_correct = (
        "<think>h1</think><search>Project Helios</search><information>obs1</information>"
        "<think>h2</think><search>Mira Vance</search><information>obs2</information>"
        "<think>h3</think><search>Estonia astronomy</search><information>obs3</information>"
        "<think>h4</think><search>Tartu history</search><information>obs4</information>"
        "<think>ok</think><answer>Tartu Observatory</answer>"
    )
    r_concise = compute_trajectory_reward(two_hop_correct, ["Tartu Observatory"], min_hops=2, config=gated_cfg)
    r_verbose = compute_trajectory_reward(four_hop_correct, ["Tartu Observatory"], min_hops=2, config=gated_cfg)
    assert r_concise.total_reward == 1.0
    assert r_verbose.total_reward < r_concise.total_reward


def test_duplicate_query_loop_is_unconditionally_penalized() -> None:
    dup_traj = (
        "<think>search 1</think><search>Dr. Mira Vance doctorate</search><information>obs</information>"
        "<think>search same thing</think><search>Dr Mira Vance doctorate!</search><information>obs</information>"
        "<think>done</think><answer>Tartu Observatory</answer>"
    )
    rb = compute_trajectory_reward(dup_traj, ["Tartu Observatory"], min_hops=2)
    assert rb.duplicate_queries == 1
    assert rb.dup_penalty_applied > 0.0
    assert rb.total_reward < 1.0


def test_abstention_rewards_honest_verification_and_blocks_lazy_abstention() -> None:
    # Lazy abstention at turn 0 WITHOUT searching gets -0.5
    lazy_abstain = f"<think>Too hard, skip searching.</think><answer>{ABSTAIN_TOKEN}</answer>"
    rb_lazy = compute_trajectory_reward(lazy_abstain, ["Kenji Takahashi"], answerable=False)
    assert rb_lazy.total_reward == -0.5

    # Hallucinating an answer when second-hop evidence is missing gets -0.5
    hallucinated = (
        "<think>check compiler</think><search>Orpheus Compiler</search><information>Uses Halcyon IR.</information>"
        "<think>guess creator</think><answer>John Lattner</answer>"
    )
    rb_hallu = compute_trajectory_reward(hallucinated, ["Kenji Takahashi"], answerable=False)
    assert rb_hallu.total_reward == -0.5

    # Searching to check Halcyon IR and honestly abstaining gets +1.0
    honest_abstain = (
        "<think>check compiler</think><search>Orpheus Compiler</search><information>Uses Halcyon IR.</information>"
        "<think>check Halcyon IR</think><search>Halcyon IR designer</search><information>No docs.</information>"
        f"<think>Missing second hop evidence.</think><answer>{ABSTAIN_TOKEN}</answer>"
    )
    rb_honest = compute_trajectory_reward(honest_abstain, ["Kenji Takahashi"], answerable=False, min_hops=2)
    assert rb_honest.total_reward == 1.0


def test_four_reward_ablation_modes_and_verl_answerable_logging() -> None:
    """Verify all 4 ablation modes across wrong+excess, correct+excess, and 0-search guess."""
    from hopsearch_rl.rewards.verl_reward import compute_score

    zero_guess_wrong = "<think>guess</think><answer>Wrong</answer>"
    excess_wrong = (
        "<think>h1</think><search>q1</search><information>obs1</information>"
        "<think>h2</think><search>q2</search><information>obs2</information>"
        "<think>h3</think><search>q3</search><information>obs3</information>"
        "<think>h4</think><search>q4</search><information>obs4</information>"
        "<think>done</think><answer>Wrong</answer>"
    )
    excess_correct = (
        "<think>h1</think><search>q1</search><information>obs1</information>"
        "<think>h2</think><search>q2</search><information>obs2</information>"
        "<think>h3</think><search>q3</search><information>obs3</information>"
        "<think>h4</think><search>q4</search><information>obs4</information>"
        "<think>done</think><answer>Tartu Observatory</answer>"
    )

    # 1. no_step_penalty: 0 step penalty regardless of correctness or excess turns
    cfg_none = RewardConfig(mode="no_step_penalty", step_penalty=0.05)
    assert compute_trajectory_reward(zero_guess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_none).total_reward == 0.0
    assert compute_trajectory_reward(excess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_none).total_reward == 0.0
    assert compute_trajectory_reward(excess_correct, ["Tartu Observatory"], min_hops=2, config=cfg_none).total_reward == 1.0

    # 2. naive_all: penalizes ALL 4 searches even when wrong (-0.20) AND all 4 when correct (1.0 - 0.20 = 0.80)
    cfg_all = RewardConfig(mode="naive_all", step_penalty=0.05)
    assert compute_trajectory_reward(zero_guess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_all).total_reward == 0.0
    assert compute_trajectory_reward(excess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_all).total_reward == -0.2
    assert compute_trajectory_reward(excess_correct, ["Tartu Observatory"], min_hops=2, config=cfg_all).total_reward == 0.8

    # 3. naive_excess: unconditionally penalizes excess (4 - 2 = 2 -> -0.10) even on failed rollouts!
    cfg_exc = RewardConfig(mode="naive_excess", step_penalty=0.05)
    assert compute_trajectory_reward(zero_guess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_exc).total_reward == 0.0
    assert compute_trajectory_reward(excess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_exc).total_reward == -0.1
    assert compute_trajectory_reward(excess_correct, ["Tartu Observatory"], min_hops=2, config=cfg_exc).total_reward == 0.9

    # 4. gated: isolates the gate! Zero penalty on failed exploration (0.0), penalizes excess ONLY when correct (0.9)
    cfg_gated = RewardConfig(mode="gated", step_penalty=0.05)
    assert compute_trajectory_reward(zero_guess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_gated).total_reward == 0.0
    assert compute_trajectory_reward(excess_wrong, ["Tartu Observatory"], min_hops=2, config=cfg_gated).total_reward == 0.0
    assert compute_trajectory_reward(excess_correct, ["Tartu Observatory"], min_hops=2, config=cfg_gated).total_reward == 0.9

    # Verify verl_reward.compute_score exposes `answerable` and `answerable_zero_search`
    res_zero = compute_score(
        "hotpotqa",
        zero_guess_wrong,
        {"target": ["Tartu Observatory"], "answerable": True, "num_hops": 2},
    )
    assert res_zero["answerable"] == 1.0
    assert res_zero["answerable_zero_search"] == 1.0

    res_unans = compute_score(
        "hotpotqa",
        zero_guess_wrong,
        {"target": [ABSTAIN_TOKEN], "answerable": False, "num_hops": 2},
    )
    assert res_unans["answerable"] == 0.0
    assert res_unans["answerable_zero_search"] == 0.0
