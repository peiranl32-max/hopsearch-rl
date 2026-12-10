"""Generate publication-grade v2 charts from frozen HopSearch-RL ablation & evaluation outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_benchmark_comparison(base_v2_dir: Path, clean_eval_dir: Path, out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)

    methods = [
        ("Direct CoT\n(0 search)", "base", "direct_cot"),
        ("Single-Turn\nRAG (1×3)", "base", "single_turn_rag"),
        ("Fixed-Rewrite\nRAG (3×3)", "base", "fixed_rewrite_rag"),
        ("Budget-Matched\nRAG (5×3)", "base", "budget_matched_rag"),
        ("Base 3B\nMulti-Turn", "base", "multiturn_agent"),
        ("GRPO\nno_step_pen", "clean", "ablation_no_step_penalty_seed42"),
        ("HopSearch-RL\n(Gated)", "clean", "ablation_gated_seed42"),
    ]

    split_meta = [
        ("id", "HotpotQA In-Domain (n = 888, Audited)"),
        ("ood", "2WikiMultihopQA Zero-Shot OOD (n = 264, Audited)"),
    ]

    for ax, (split, title) in zip(axes, split_meta):
        base_json = json.loads((base_v2_dir / "base_qwen25_3b" / f"eval_{split}.json").read_text(encoding="utf-8"))
        strict_vals, strict_lo, strict_hi = [], [], []
        loose_vals = []
        labels = []

        for label, src, key in methods:
            labels.append(label)
            if src == "base":
                m = base_json[key]
            else:
                m = json.loads((clean_eval_dir / key / f"eval_{split}.json").read_text(encoding="utf-8"))["multiturn_agent"]
            s_em = m["overall_strict_em"] * 100.0
            ci = m["overall_strict_em_ci95"]
            strict_vals.append(s_em)
            strict_lo.append(max(0.0, s_em - ci["ci95_low"] * 100.0))
            strict_hi.append(max(0.0, ci["ci95_high"] * 100.0 - s_em))
            loose_vals.append(m["overall_loose_em"] * 100.0)

        x = np.arange(len(labels))
        w = 0.38
        colors_strict = ["#94A3B8"] * 5 + ["#3B82F6", "#059669"]
        colors_loose = ["#CBD5E1"] * 5 + ["#93C5FD", "#6EE7B7"]

        bars1 = ax.bar(
            x - w / 2,
            strict_vals,
            width=w,
            color=colors_strict,
            edgecolor="#1E293B",
            linewidth=0.6,
            yerr=[strict_lo, strict_hi],
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
            label="Strict EM (95% Paired Bootstrap CI)",
        )
        bars2 = ax.bar(
            x + w / 2,
            loose_vals,
            width=w,
            color=colors_loose,
            edgecolor="#475569",
            linewidth=0.5,
            hatch="//",
            label="Loose EM (Pre-registered 4-Rule Cascade)",
        )

        for b, val, hi in zip(bars1, strict_vals, strict_hi):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + hi + 0.9,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if val > 30 else "normal",
                color="#0F172A",
            )
        for b, val, s_val in zip(bars2, loose_vals, strict_vals):
            if abs(val - s_val) >= 2.8 or s_val == 0:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    val + 0.9,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color="#475569",
                )

        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.8)
        ax.set_ylim(0, 56)
        if split == "id":
            ax.set_ylabel("Exact Match (%)")
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Unified v2 Benchmark: Qwen2.5-3B-Instruct Baselines vs. HopSearch-RL (topk=3, max_doc=1200, max_ctx=12000)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Note: Error bars show 2,000-resample paired bootstrap 95% CIs (evaluation-sample uncertainty only; excludes multi-seed training variance).",
        ha="center",
        fontsize=8.5,
        color="#64748B",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_reward_ablation(parsed_summary: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

    styles = {
        "ablation_no_step_penalty_seed42": ("no_step_penalty (seed=42)", "#3B82F6", "-", "o", 2.0),
        "ablation_naive_excess_seed42": ("naive_excess (seed=42)", "#F59E0B", "-", "s", 2.0),
        "ablation_gated_seed42": ("gated [Ours] (seed=42)", "#059669", "-", "D", 2.5),
        "ablation_gated_seed123": ("gated [Ours] (seed=123)", "#10B981", "--", "D", 1.9),
        "ablation_naive_all_seed42": ("naive_all (seed=42)", "#DC2626", "-", "X", 2.4),
        "ablation_naive_all_seed123": ("naive_all (seed=123)", "#F87171", "--", "X", 1.9),
    }

    for run_key, (label, color, ls, marker, lw) in styles.items():
        vps = parsed_summary[run_key]["val_points"]
        steps = [v["step"] for v in vps]
        id_em = [v["id_em"] * 100.0 for v in vps]
        ood_em = [v["ood_em"] * 100.0 for v in vps]
        id_turns = [v["id_turns"] for v in vps]
        id_zero = [v["id_zero_ans"] * 100.0 for v in vps]

        axes[0, 0].plot(steps, id_em, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)
        axes[0, 1].plot(steps, ood_em, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)
        axes[1, 0].plot(steps, id_turns, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)
        axes[1, 1].plot(steps, id_zero, label=label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)

    axes[0, 0].set_title("A. HotpotQA ID Validation Strict EM (n = 888)")
    axes[0, 0].set_ylabel("Strict EM (%)")
    axes[0, 0].set_ylim(-2, 50)
    axes[0, 0].annotate(
        "naive_all drops\n-13 to -16pp\n(both seeds)",
        xy=(60, 27.6),
        xytext=(24, 21),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
        fontsize=8.6,
        color="#B91C1C",
        fontweight="bold",
    )

    axes[0, 1].set_title("B. 2WikiMultihopQA Zero-Shot OOD Strict EM (n = 264)")
    axes[0, 1].set_ylabel("Strict EM (%)")
    axes[0, 1].set_ylim(-2, 45)
    axes[0, 1].annotate(
        "gated (s42): 38.3%\n(Best OOD)",
        xy=(60, 38.26),
        xytext=(38, 40.5),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
        fontsize=8.8,
        color="#047857",
        fontweight="bold",
    )

    axes[1, 0].set_title("C. Average Search Turns per Trajectory (ID)")
    axes[1, 0].set_xlabel("GRPO Training Step")
    axes[1, 0].set_ylabel("Avg Search Turns")
    axes[1, 0].set_ylim(0.5, 2.8)
    axes[1, 0].axhline(1.60, color="#059669", linestyle=":", alpha=0.5)

    axes[1, 1].set_title("D. Answerable Zero-Search Rate (Collapse Monitor, ID)")
    axes[1, 1].set_xlabel("GRPO Training Step")
    axes[1, 1].set_ylabel("Zero-Search Rate on Answerable (%)")
    axes[1, 1].set_ylim(-1, 40)
    axes[1, 1].axhline(35.0, color="#64748B", linestyle=":", linewidth=1.2, label="Pre-registered 35% threshold")

    for ax in axes.flat:
        ax.set_xticks([0, 20, 40, 60])
    axes[0, 0].legend(loc="lower right", fontsize=8.0)
    axes[1, 1].legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Controlled 4-Mode Reward Ablation & Dual-Seed Verification (verl 0.5.0 GRPO, Qwen2.5-3B-Instruct)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_training_dynamics(parsed_summary: dict[str, Any], out_path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    runs = [
        ("ablation_no_step_penalty_seed42", "no_step_penalty (s42)", "#3B82F6"),
        ("ablation_naive_excess_seed42", "naive_excess (s42)", "#F59E0B"),
        ("ablation_gated_seed42", "gated [Ours] (s42)", "#059669"),
        ("ablation_naive_all_seed42", "naive_all (s42)", "#DC2626"),
    ]

    for key, label, color in runs:
        ts = parsed_summary[key]["train_steps"]
        steps = [t["step"] for t in ts]
        rew = [t["reward"] for t in ts]
        ent = [t["entropy"] for t in ts]
        rlen = [t["resp_len"] for t in ts]

        axes[0].plot(steps, rew, label=label, color=color, linewidth=1.8, alpha=0.9)
        axes[1].plot(steps, ent, label=label, color=color, linewidth=1.8, alpha=0.9)
        axes[2].plot(steps, rlen, label=label, color=color, linewidth=1.8, alpha=0.9)

    axes[0].set_title("Training Batch Mean Reward")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Mean Reward")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Policy Token Entropy")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Entropy (nats)")

    axes[2].set_title("Mean Response Length (Tokens)")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Tokens / Trajectory")

    fig.suptitle(
        "GRPO 60-Step Online Training Dynamics Across Controlled Reward Modes (seed=42)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-v2-dir", type=Path, required=True)
    parser.add_argument("--clean-eval-dir", type=Path, required=True)
    parser.add_argument("--parsed-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    parsed = json.loads(args.parsed_summary.read_text(encoding="utf-8"))
    plot_benchmark_comparison(args.base_v2_dir, args.clean_eval_dir, args.out_dir / "benchmark_comparison.png")
    plot_reward_ablation(parsed, args.out_dir / "reward_ablation.png")
    plot_training_dynamics(parsed, args.out_dir / "training_dynamics.png")
    print(f"Generated 3 v2 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
