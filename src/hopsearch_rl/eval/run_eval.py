"""Unified CLI evaluator comparing Direct CoT, Static/Budget RAG Baselines, and Multi-turn Agentic RL.

Usage:
1. Offline local smoke verification (zero GPU / API needed):
   `python -m hopsearch_rl.eval.run_eval --demo-offline`

2. Unified Cloud GPU evaluation (same command across all paradigms, only change `--paradigm`):
   `python -m hopsearch_rl.eval.run_eval --corpus ./artifacts/data/corpus.jsonl --parquet ./artifacts/data/val.parquet --api-base http://127.0.0.1:8001/v1 --model /path/to/model --paradigm multiturn_agent --predictions-dir ./outputs/preds --output ./outputs/summary.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence
import urllib.error
import urllib.request

from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.data.schema import MultiHopExample
from hopsearch_rl.eval.diagnostics import (
    TrajectoryEvalRecord,
    build_per_sample_eval_row,
    compute_behavioral_diagnostics,
)
from hopsearch_rl.eval.workflow_baselines import (
    run_budget_matched_rag,
    run_direct_cot,
    run_fixed_rewrite_workflow_rag,
    run_multiturn_agent_rollout,
    run_single_turn_rag,
)
from hopsearch_rl.protocol import ABSTAIN_TOKEN
from hopsearch_rl.retrieval.index_engine import BM25Index


class OpenAICompatibleGenerator:
    """Zero-dependency HTTP client supporting both text prompts and native OpenAI `tools` chat."""

    def __init__(self, api_base: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0) -> None:
        self.endpoint = api_base.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"HTTP {exc.code} from {self.endpoint}: {detail}") from exc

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
        payload = self._post_chat(body)
        return str(payload["choices"][0]["message"].get("content") or "")

    def chat_with_tools(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "tools": list(tools),
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": 512,
        }
        payload = self._post_chat(body)
        msg = dict(payload["choices"][0]["message"])
        return {
            "role": msg.get("role", "assistant"),
            "content": msg.get("content") or "",
            **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {}),
        }


class _OfflineDemoAgent:
    """Deterministic multi-hop + abstention reference agent for local pipeline smoke checks."""

    def generate(self, system_prompt: str, user_prompt: str, stop: Sequence[str] | None = None) -> str:
        if "You have NO search tool in this mode." in user_prompt:
            return "<think>Cannot verify synthetic entity facts without search.</think><answer>Unknown</answer>"

        if "diverse search queries" in system_prompt:
            q = user_prompt.strip()
            return f"1. {q}\n2. {q} history\n- {q} details\n4. {q} background\n5. {q} origin"

        if "Retrieved Evidence:" in user_prompt or "Deduplicated Evidence:" in user_prompt:
            if "Tartu Observatory" in user_prompt:
                return "<think>Verified Tartu Observatory.</think><answer>Tartu Observatory</answer>"
            if "port 4719" in user_prompt:
                return "<think>Verified UDP port 4719.</think><answer>4719</answer>"
            if "2019" in user_prompt and "2016" in user_prompt:
                return "<think>VeloxDB (2016) < CinderPeak (2019).</think><answer>VeloxDB</answer>"
            return f"<think>Missing hop evidence.</think><answer>{ABSTAIN_TOKEN}</answer>"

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


def write_per_sample_jsonl(records: Sequence[TrajectoryEvalRecord], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            row = build_per_sample_eval_row(rec)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def format_markdown_summary(results_by_paradigm: dict[str, dict[str, Any]]) -> str:
    header = (
        "| Paradigm | Strict EM (Overall) | Loose EM (Overall) | Ans Strict EM | Valid Rate | Abstain F1 (Strict/Loose) | Avg Turns | Avg Ret Tokens | Zero-Search (Ans) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = [header]
    for name, d in results_by_paradigm.items():
        ci = d.get("overall_strict_em_ci95", {})
        ci_str = f" [{ci.get('ci95_low', 0):.3f}, {ci.get('ci95_high', 0):.3f}]" if ci else ""
        rows.append(
            f"| `{name}` | {d['overall_strict_em']:.4f}{ci_str} | {d['overall_loose_em']:.4f} | "
            f"{d['answerable_em']:.4f} | {d['format_valid_rate']:.3f} | "
            f"{d['abstention_f1']:.3f} / {d['abstention_loose_f1']:.3f} | "
            f"{d['avg_search_turns']:.2f} | {d['avg_retrieved_tokens']:.1f} | "
            f"{d['answerable_zero_search_rate']:.3f} |"
        )
    return "\n".join(rows)


def evaluate_paradigms(
    examples: Sequence[MultiHopExample],
    index: BM25Index,
    llm: Any,
    paradigms: Sequence[str],
    *,
    topk: int = 3,
    max_doc_chars: int = 1200,
    max_context_chars: int = 12000,
    max_turns: int = 5,
    predictions_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Run requested paradigms under identical retrieval parameters & return summary diagnostics."""
    summary: dict[str, dict[str, Any]] = {}
    for p_name in paradigms:
        if p_name == "direct_cot":
            recs = [run_direct_cot(ex, llm) for ex in examples]
            req_search = False
        elif p_name == "single_turn_rag":
            recs = [
                run_single_turn_rag(
                    ex, index, llm, topk=topk, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars
                )
                for ex in examples
            ]
            req_search = True
        elif p_name == "fixed_rewrite_rag":
            recs = [
                run_fixed_rewrite_workflow_rag(
                    ex, index, llm, topk=topk, max_doc_chars=max_doc_chars, max_context_chars=max_context_chars
                )
                for ex in examples
            ]
            req_search = True
        elif p_name == "budget_matched_rag":
            recs = [
                run_budget_matched_rag(
                    ex,
                    index,
                    llm,
                    max_queries=max_turns,
                    topk=topk,
                    max_doc_chars=max_doc_chars,
                    max_context_chars=max_context_chars,
                )
                for ex in examples
            ]
            req_search = True
        elif p_name == "multiturn_agent":
            recs = [
                run_multiturn_agent_rollout(
                    ex,
                    index,
                    llm,
                    max_turns=max_turns,
                    topk=topk,
                    max_doc_chars=max_doc_chars,
                    max_context_chars=max_context_chars,
                )
                for ex in examples
            ]
            req_search = True
        else:
            raise ValueError(f"Unknown paradigm: {p_name}")

        if predictions_dir is not None:
            write_per_sample_jsonl(recs, predictions_dir / f"{p_name}.jsonl")
        summary[p_name] = compute_behavioral_diagnostics(recs, require_search_for_abstention=req_search)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified evaluator across RAG baselines and Multi-turn Agentic RL.")
    parser.add_argument("--demo-offline", action="store_true", help="Run deterministic local comparison demo.")
    parser.add_argument("--corpus", type=Path, help="Path to corpus.jsonl")
    parser.add_argument("--parquet", type=Path, help="Path to evaluation .parquet file")
    parser.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--paradigm",
        choices=["direct_cot", "single_turn_rag", "fixed_rewrite_rag", "budget_matched_rag", "multiturn_agent", "all"],
        default="all",
    )
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-doc-chars", type=int, default=1200)
    parser.add_argument("--max-context-chars", type=int, default=12000)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--predictions-dir", type=Path, default=None)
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

    all_paradigms = ["direct_cot", "single_turn_rag", "fixed_rewrite_rag", "budget_matched_rag", "multiturn_agent"]
    paradigms = all_paradigms if args.paradigm == "all" else [args.paradigm]

    summary = evaluate_paradigms(
        examples,
        index,
        llm,
        paradigms,
        topk=args.topk,
        max_doc_chars=args.max_doc_chars,
        max_context_chars=args.max_context_chars,
        max_turns=args.max_turns,
        predictions_dir=args.predictions_dir,
    )

    print("\n=== HopSearch-RL Unified Paradigm Comparison ===")
    print(format_markdown_summary(summary))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
