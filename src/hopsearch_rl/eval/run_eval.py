"""Unified CLI evaluator: compares Static Workflow RAG vs Multi-turn Agentic RL on ID & OOD splits.

Usage:
1. Offline local smoke verification (zero GPU / API needed):
   `python -m hopsearch_rl.eval.run_eval --demo-offline`

2. Cloud GPU evaluation against SGLang / vLLM server (Base / SFT / GRPO / DAPO checkpoints):
   `python -m hopsearch_rl.eval.run_eval --corpus ./artifacts/hotpot_2wiki_v1/corpus.jsonl --parquet ./artifacts/hotpot_2wiki_v1/test_ood.parquet --api-base http://127.0.0.1:8001/v1 --model Qwen/Qwen2.5-3B-Instruct --paradigm multiturn_agent --output ./outputs/eval_ood_dapo.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence
import urllib.request

from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.data.schema import MultiHopExample
from hopsearch_rl.eval.diagnostics import compute_behavioral_diagnostics
from hopsearch_rl.eval.workflow_baselines import (
    run_fixed_rewrite_workflow_rag,
    run_multiturn_agent_rollout,
    run_single_turn_rag,
)
from hopsearch_rl.protocol import ABSTAIN_TOKEN
from hopsearch_rl.retrieval.index_engine import BM25Index


class OpenAICompatibleGenerator:
    """Zero-dependency HTTP client for SGLang / vLLM `/v1/chat/completions` endpoints."""

    def __init__(self, api_base: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0) -> None:
        self.endpoint = api_base.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 512,
        }
        if stop:
            body["stop"] = list(stop)

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])


class _OfflineDemoAgent:
    """Deterministic multi-hop + abstention reference agent for local pipeline smoke check."""

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str:
        if "Generate 3 diverse search queries" in system_prompt:
            q = user_prompt.strip()
            return f"{q}\n{q} history\n{q} details"

        if "Retrieved Evidence:" in user_prompt or "Deduplicated Evidence:" in user_prompt:
            if "Tartu Observatory" in user_prompt:
                return "<think>Verified Tartu Observatory.</think><answer>Tartu Observatory</answer>"
            if "port 4719" in user_prompt:
                return "<think>Verified UDP port 4719.</think><answer>4719</answer>"
            if "2019" in user_prompt and "2016" in user_prompt:
                return "<think>VeloxDB (2016) < CinderPeak (2019).</think><answer>VeloxDB</answer>"
            return f"<think>Missing hop evidence.</think><answer>{ABSTAIN_TOKEN}</answer>"

        # Multi-turn sequential policy
        if "Trajectory so far:" not in user_prompt:
            if "Project Helios" in user_prompt:
                return "<think>Find architect of 2021 Project Helios.</think><search>Project Helios 2021 atmospheric lidar</search>"
            if "CinderPeak Engine" in user_prompt:
                return "<think>Check CinderPeak release year.</think><search>CinderPeak Engine release year</search>"
            if "Zephyr-7" in user_prompt:
                return "<think>Single hop lookup.</think><search>Zephyr-7 Telemetry Protocol default port</search>"
            if "Orpheus Compiler" in user_prompt:
                return "<think>Find IR used by Orpheus Compiler.</think><search>Orpheus Compiler intermediate representation</search>"
            if "Cobalt Harbor Terminal" in user_prompt:
                return "<think>Hop 1: ferry line at Cobalt Harbor.</think><search>Cobalt Harbor Terminal ferry line</search>"

        # Subsequent turns conditioned on previous observations
        if "Dr. Mira Vance" in user_prompt and "Tartu Observatory" not in user_prompt:
            return "<think>Hop 2: query Dr. Mira Vance.</think><search>Dr. Mira Vance doctorate</search>"
        if "Tartu Observatory" in user_prompt:
            return "<think>Solved.</think><answer>Tartu Observatory</answer>"

        if "2019" in user_prompt and "VeloxDB" not in user_prompt.split("Trajectory so far:")[1]:
            return "<think>Hop 2: check VeloxDB release year.</think><search>VeloxDB release year</search>"
        if "2019" in user_prompt and "2016" in user_prompt:
            return "<think>2016 is earlier than 2019.</think><answer>VeloxDB</answer>"

        if "port 4719" in user_prompt:
            return "<think>Single hop answered in 1 search.</think><answer>4719</answer>"

        if "Halcyon IR" in user_prompt and "Halcyon IR designer" not in user_prompt:
            return "<think>Hop 2: check Halcyon IR designer.</think><search>Halcyon IR designer year</search>"
        if "Halcyon IR designer" in user_prompt:
            return f"<think>Halcyon IR document is missing from corpus; abstain.</think><answer>{ABSTAIN_TOKEN}</answer>"

        if "Borealis Ferry" in user_prompt and "Nordvik Shipyard" not in user_prompt:
            return "<think>Hop 2: find shipyard of Borealis Ferry.</think><search>Borealis Ferry flagship vessel shipyard</search>"
        if "Nordvik Shipyard" in user_prompt and "Bergen" not in user_prompt:
            return "<think>Hop 3: find Nordvik Shipyard headquarters.</think><search>Nordvik Shipyard headquartered city</search>"
        if "Bergen" in user_prompt:
            return "<think>3-hop chain complete.</think><answer>Bergen</answer>"

        return f"<think>Cannot verify.</think><answer>{ABSTAIN_TOKEN}</answer>"


def load_examples_from_parquet(parquet_path: Path) -> list[MultiHopExample]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    examples: list[MultiHopExample] = []
    for r in rows:
        extra = r["extra_info"]
        gt = r["reward_model"]["ground_truth"]
        examples.append(
            MultiHopExample(
                sample_id=str(extra["sample_id"]),
                question=str(extra["question"]),
                answers=tuple(gt["target"]),
                supporting_titles=tuple(extra.get("supporting_titles", [])),
                num_hops=int(extra.get("num_hops", 2)),
                answerable=bool(extra.get("answerable", True)),
                withheld_titles=tuple(extra.get("withheld_titles", [])),
                dataset_name=str(r["data_source"]),
                split=str(extra.get("split", "eval")),
                question_type=str(extra.get("question_type", "bridge")),
            )
        )
    return examples


def format_markdown_summary(results_by_paradigm: dict[str, dict[str, Any]]) -> str:
    header = (
        "| Paradigm | Ans EM | Ans F1 | Abstain F1 | Avg Turns | 1-Hop / 2-Hop / 3+-Hop Turns | Doc Recall |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for name, d in results_by_paradigm.items():
        hops = d.get("avg_turns_by_hop", {})
        h_str = f"{hops.get('1_hop', '-')} / {hops.get('2_hop', '-')} / {hops.get('3plus_hop', '-')}"
        rows.append(
            f"| `{name}` | {d['answerable_em']:.2f} | {d['answerable_f1']:.2f} | "
            f"{d['abstention_f1']:.2f} | {d['avg_search_turns']:.2f} | {h_str} | "
            f"{d.get('supporting_doc_recall') or 0.0:.2f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Workflow RAG vs Multi-turn Agentic RL.")
    parser.add_argument("--demo-offline", action="store_true", help="Run deterministic local comparison demo.")
    parser.add_argument("--corpus", type=Path, help="Path to corpus.jsonl")
    parser.add_argument("--parquet", type=Path, help="Path to evaluation .parquet file")
    parser.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--paradigm",
        choices=["single_turn_rag", "fixed_rewrite_rag", "multiturn_agent", "all"],
        default="all",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.demo_offline:
        passages, examples = build_mock_corpus_and_examples()
        index = BM25Index([p.to_dict() for p in passages])
        llm: Any = _OfflineDemoAgent()
    else:
        if not args.corpus or not args.parquet:
            raise SystemExit("Provide --corpus and --parquet, or pass --demo-offline.")
        index = BM25Index.from_jsonl(args.corpus)
        examples = load_examples_from_parquet(args.parquet)
        llm = OpenAICompatibleGenerator(api_base=args.api_base, model=args.model)

    paradigms = (
        ["single_turn_rag", "fixed_rewrite_rag", "multiturn_agent"]
        if args.paradigm == "all"
        else [args.paradigm]
    )

    summary: dict[str, dict[str, Any]] = {}
    for p_name in paradigms:
        if p_name == "single_turn_rag":
            recs = [run_single_turn_rag(ex, index, llm, topk=2) for ex in examples]
        elif p_name == "fixed_rewrite_rag":
            recs = [run_fixed_rewrite_workflow_rag(ex, index, llm, topk_per_query=1) for ex in examples]
        else:
            recs = [run_multiturn_agent_rollout(ex, index, llm, max_turns=5, topk=1) for ex in examples]
        summary[p_name] = compute_behavioral_diagnostics(recs)

    print("\n=== HopSearch-RL Paradigm Comparison ===")
    print(format_markdown_summary(summary))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
