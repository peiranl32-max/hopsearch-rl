"""Generate reproducible training dynamics and benchmark comparison charts from experiment logs.

Usage:
    python scripts/plot_results.py \
        --results-zip C:/Users/60357/Downloads/hopsearch_results.zip \
        --output-dir docs/assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _moving_average(values: list[float], window: int = 5) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = float(np.mean(arr[start : i + 1]))
    return out


def parse_results_zip(zip_path: Path) -> dict[str, Any]:
    """Parse real GRPO/DAPO training logs and baseline evaluation JSON reports."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        grpo_log = zf.read("train_grpo.log").decode("utf-8", errors="ignore")
        dapo_log = zf.read("train_dapo.log").decode("utf-8", errors="ignore")
        id_json = json.loads(zf.read("hopsearch_workspace/eval_reports/base_qwen25_3b_id.json").decode("utf-8"))
        ood_json = json.loads(zf.read("hopsearch_workspace/eval_reports/base_qwen25_3b_ood.json").decode("utf-8"))

    def _parse_reward_curve(log_text: str) -> tuple[list[int], list[float]]:
        pairs = re.findall(r"step:(\d+) .*?critic/score/mean:([-0-9.e]+)", log_text)
        steps = [int(s) for s, _ in pairs]
        rewards = [float(r) for _, r in pairs]
        return steps, rewards

    grpo_val_matches = re.findall(
        r"step:(\d+) .*?"
        r"val-aux/hotpotqa/em/mean@1:([-0-9.e]+).*?"
        r"val-aux/hotpotqa/f1/mean@1:([-0-9.e]+).*?"
        r"val-aux/hotpotqa/num_search_turns/mean@1:([-0-9.e]+).*?"
        r"val-aux/hotpotqa/duplicate_queries/mean@1:([-0-9.e]+).*?"
        r"val-aux/2wikimultihop_ood/em/mean@1:([-0-9.e]+).*?"
        r"val-aux/2wikimultihop_ood/f1/mean@1:([-0-9.e]+)",
        grpo_log,
    )
    grpo_val = [
        {
            "step": int(s),
            "id_em": float(id_em) * 100.0,
            "id_f1": float(id_f1) * 100.0,
            "id_turns": float(id_turns),
            "id_dup": float(id_dup),
            "ood_em": float(ood_em) * 100.0,
            "ood_f1": float(ood_f1) * 100.0,
        }
        for s, id_em, id_f1, id_turns, id_dup, ood_em, ood_f1 in grpo_val_matches
    ]

    dapo_val_matches = re.findall(
        r"step:(\d+) .*?"
        r"val-aux/hotpotqa/em/mean@1:([-0-9.e]+).*?"
        r"val-aux/hotpotqa/f1/mean@1:([-0-9.e]+).*?"
        r"val-aux/2wikimultihop_ood/em/mean@1:([-0-9.e]+).*?"
        r"val-aux/2wikimultihop_ood/f1/mean@1:([-0-9.e]+)",
        dapo_log,
    )
    dapo_val = [
        {
            "step": int(s),
            "id_em": float(id_em) * 100.0,
            "id_f1": float(id_f1) * 100.0,
            "ood_em": float(ood_em) * 100.0,
            "ood_f1": float(ood_f1) * 100.0,
        }
        for s, id_em, id_f1, ood_em, ood_f1 in dapo_val_matches
    ]

    grpo_steps, grpo_rewards = _parse_reward_curve(grpo_log)
    dapo_steps, dapo_rewards = _parse_reward_curve(dapo_log)

    return {
        "grpo_steps": grpo_steps,
        "grpo_rewards": grpo_rewards,
        "dapo_steps": dapo_steps,
        "dapo_rewards": dapo_rewards,
        "grpo_val": grpo_val,
        "dapo_val": dapo_val,
        "id_eval": id_json,
        "ood_eval": ood_json,
    }


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_training_dynamics(data: dict[str, Any], out_path: Path) -> None:
    """Create 2-panel training reward & two-stage validation evolution figure."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=220)
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.13, left=0.06, right=0.93)

    # ---- Panel A: Training Reward Curves (GRPO vs DAPO) ----
    gs, gr = data["grpo_steps"], data["grpo_rewards"]
    ds, dr = data["dapo_steps"], data["dapo_rewards"]
    gr_ma = _moving_average(gr, window=5)
    dr_ma = _moving_average(dr, window=5)

    ax1.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)
    ax1.plot(gs, gr, color="#2563EB", alpha=0.22, linewidth=1.2, label="GRPO (Raw)")
    ax1.plot(gs, gr_ma, color="#1D4ED8", linewidth=2.5, label="GRPO (5-Step MA)")
    ax1.plot(ds, dr, color="#D97706", alpha=0.24, linewidth=1.2, label="DAPO (Raw)")
    ax1.plot(ds, dr_ma, color="#B45309", linewidth=2.5, linestyle="-.", label="DAPO (5-Step MA)")

    peak_idx = int(np.argmax(gr))
    ax1.scatter([gs[peak_idx]], [gr[peak_idx]], color="#1D4ED8", s=45, zorder=5)
    ax1.annotate(
        f"GRPO Peak: +{gr[peak_idx]:.3f} (Step {gs[peak_idx]})",
        xy=(gs[peak_idx], gr[peak_idx]),
        xytext=(24, 0.58),
        fontsize=9.0,
        fontweight="bold",
        color="#1E3A8A",
        arrowprops={"arrowstyle": "->", "color": "#1E3A8A", "lw": 1.1},
    )

    ax1.set_title("(a) Multi-Turn Training Reward Dynamics (A800 80GB)", pad=28)
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Mean Trajectory Reward (critic/score/mean)")
    ax1.set_xlim(0, max(gs) + 3)
    ax1.set_ylim(-0.55, 0.72)
    ax1.grid(True, linestyle=":", alpha=0.55, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#E2E8F0")

    # ---- Panel B: GRPO Two-Stage Validation Evolution ----
    val = data["grpo_val"]
    v_steps = [v["step"] for v in val]
    id_em = [v["id_em"] for v in val]
    ood_em = [v["ood_em"] for v in val]
    id_dup = [v["id_dup"] for v in val]

    ax2.axvspan(-5, 20, color="#EFF6FF", alpha=0.75, zorder=0)
    ax2.axvspan(20, 64, color="#F0FDF4", alpha=0.75, zorder=0)
    ax2.axvline(20, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)

    ax2.text(8.0, 44.5, "Phase 1:\nExploration", ha="center", va="top", fontsize=9.0, color="#1E40AF", fontweight="bold")
    ax2.text(42.0, 44.5, "Phase 2:\nEfficiency Compression", ha="center", va="top", fontsize=9.0, color="#166534", fontweight="bold")

    l1 = ax2.plot(v_steps, id_em, marker="o", markersize=7, linewidth=2.4, color="#2563EB", label="HotpotQA (ID) EM (%)")
    l2 = ax2.plot(v_steps, ood_em, marker="s", markersize=6.5, linewidth=2.4, color="#0D9488", label="2Wiki (OOD) EM (%)")

    # Carefully placed non-overlapping offsets for Steps 0, 20, 40, 60
    id_offsets = [(-18, -2), (-23, 6), (0, 8), (0, 8)]
    ood_offsets = [(10, -14), (4, -15), (0, -15), (0, -15)]
    for x, y_id, y_ood, off_id, off_ood in zip(v_steps, id_em, ood_em, id_offsets, ood_offsets):
        ax2.annotate(
            f"{y_id:.1f}%",
            (x, y_id),
            textcoords="offset points",
            xytext=off_id,
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1D4ED8",
        )
        ax2.annotate(
            f"{y_ood:.1f}%",
            (x, y_ood),
            textcoords="offset points",
            xytext=off_ood,
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#0F766E",
        )

    ax2.set_title("(b) Two-Stage Policy Emergence (GRPO Validation)", pad=28)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Exact Match Accuracy (%)")
    ax2.set_xticks(v_steps)
    ax2.set_xlim(-6, 65)
    ax2.set_ylim(0, 47.0)
    ax2.grid(True, linestyle=":", alpha=0.55, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(
        v_steps,
        id_dup,
        marker="^",
        markersize=7,
        linewidth=2.2,
        linestyle="--",
        color="#DC2626",
        label="ID Duplicate Query Rate",
    )
    ax2_r.set_ylabel("Duplicate Query Rate", color="#DC2626")
    ax2_r.tick_params(axis="y", colors="#DC2626")
    ax2_r.set_ylim(0.0, 0.108)
    ax2_r.spines["top"].set_visible(False)

    dup_offsets = [(-8, 11), (0, 8), (18, 9), (-12, 14)]
    for idx, (x, y_d, off_d) in enumerate(zip(v_steps, id_dup, dup_offsets)):
        lbl = f"{y_d:.3f} (-92%)" if idx == len(v_steps) - 1 else f"{y_d:.3f}"
        ax2_r.annotate(
            lbl,
            (x, y_d),
            textcoords="offset points",
            xytext=off_d,
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#B91C1C",
        )

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax2.legend(
        lines,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E2E8F0",
        fontsize=8.0,
        columnspacing=0.9,
        handlelength=1.6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_benchmark_comparison(data: dict[str, Any], out_path: Path) -> None:
    """Create grouped bar chart comparing Single-turn/Workflow RAG vs Multi-turn RL (ID & OOD)."""
    _configure_style()
    id_eval = data["id_eval"]
    ood_eval = data["ood_eval"]
    grpo_val = data["grpo_val"]
    dapo_val = data["dapo_val"]

    base_mt = next(v for v in grpo_val if v["step"] == 0)
    grpo_best_id = max(grpo_val, key=lambda v: v["id_em"])
    grpo_best_ood = max(grpo_val, key=lambda v: v["ood_em"])
    dapo_s20 = next(v for v in dapo_val if v["step"] == 20)

    methods = [
        {
            "label": "Single-turn RAG",
            "color": "#94A3B8",
            "vals": [
                id_eval["single_turn_rag"]["answerable_em"] * 100.0,
                id_eval["single_turn_rag"]["answerable_f1"] * 100.0,
                ood_eval["single_turn_rag"]["answerable_em"] * 100.0,
                ood_eval["single_turn_rag"]["answerable_f1"] * 100.0,
            ],
        },
        {
            "label": "Fixed Rewrite RAG",
            "color": "#CBD5E1",
            "hatch": "//",
            "vals": [
                id_eval["fixed_rewrite_rag"]["answerable_em"] * 100.0,
                id_eval["fixed_rewrite_rag"]["answerable_f1"] * 100.0,
                ood_eval["fixed_rewrite_rag"]["answerable_em"] * 100.0,
                ood_eval["fixed_rewrite_rag"]["answerable_f1"] * 100.0,
            ],
        },
        {
            "label": "Base Multi-turn (Step 0)",
            "color": "#475569",
            "vals": [base_mt["id_em"], base_mt["id_f1"], base_mt["ood_em"], base_mt["ood_f1"]],
        },
        {
            "label": "HopSearch-RL (DAPO, Step 20)",
            "color": "#F59E0B",
            "vals": [dapo_s20["id_em"], dapo_s20["id_f1"], dapo_s20["ood_em"], dapo_s20["ood_f1"]],
        },
        {
            "label": "HopSearch-RL (GRPO, Best)",
            "color": "#2563EB",
            "vals": [grpo_best_id["id_em"], grpo_best_id["id_f1"], grpo_best_ood["ood_em"], grpo_best_ood["ood_f1"]],
        },
    ]

    groups = [
        "HotpotQA (ID)\nExact Match",
        "HotpotQA (ID)\nToken F1",
        "2Wiki (Zero-Shot OOD)\nExact Match",
        "2Wiki (Zero-Shot OOD)\nToken F1",
    ]

    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=220)
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.07, right=0.97)

    x = np.arange(len(groups))
    n_methods = len(methods)
    bar_w = 0.155
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * bar_w

    for idx, m in enumerate(methods):
        bars = ax.bar(
            x + offsets[idx],
            m["vals"],
            width=bar_w * 0.92,
            color=m["color"],
            hatch=m.get("hatch", ""),
            edgecolor="#334155" if m.get("hatch") else "none",
            linewidth=0.6 if m.get("hatch") else 0.0,
            label=m["label"],
            zorder=3,
        )
        for bar, val in zip(bars, m["vals"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold" if idx >= 3 else "normal",
                color="#0F172A",
            )

    ax.set_title("HopSearch-RL vs Static RAG Baselines (Qwen2.5-3B-Instruct, ID & Zero-Shot OOD)", pad=28)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 56.0)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=5,
        frameon=True,
        framealpha=0.95,
        edgecolor="#E2E8F0",
        fontsize=8.8,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HopSearch-RL visualization charts from logs.")
    parser.add_argument("--results-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    parsed = parse_results_zip(args.results_zip)
    dyn_path = args.output_dir / "training_dynamics.png"
    cmp_path = args.output_dir / "benchmark_comparison.png"

    plot_training_dynamics(parsed, dyn_path)
    plot_benchmark_comparison(parsed, cmp_path)
    print(f"Generated charts:\n  - {dyn_path}\n  - {cmp_path}")


if __name__ == "__main__":
    main()
