"""Dataset pipeline: converts multi-hop QA benchmarks into frozen `verl` Parquet splits + retrieval corpus.

Supports:
1. `--source mock`: Offline deterministic smoke dataset (0 network dependency, runs in <1s).
2. `--source huggingface`: Downloads & builds standard multi-hop benchmarks:
   - ID Train / Val: `hotpotqa/hotpot_qa` (`distractor` config)
   - OOD Test: `framolfese/2WikiMultihopQA`
   - Optional `--freeze-base-dir`: Preserves existing 300 `val` & `test_ood` sample IDs/abstention labels
     verbatim and cleanly appends additional `val` samples (e.g., 300 -> 1000) with 15% missing-hop injection.
   - Automatic abstention leakage audit (`audit_abstention_leakage`) + `paired_50_full` / `paired_50_masked` export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Sequence

from hopsearch_rl.data.abstention_audit import (
    AuditAction,
    audit_abstention_leakage,
    build_paired_abstention_examples,
)
from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.data.schema import CorpusPassage, MultiHopExample
from hopsearch_rl.retrieval.index_engine import BM25Index


def inject_missing_hop_abstentions(
    examples: Sequence[MultiHopExample],
    abstention_ratio: float = 0.15,
    seed: int = 42,
) -> list[MultiHopExample]:
    """Deterministically convert a fraction of multi-hop examples into missing-evidence abstention cases."""
    if abstention_ratio <= 0.0:
        return list(examples)

    rng = random.Random(seed)
    eligible_indices = [
        idx
        for idx, ex in enumerate(examples)
        if ex.answerable and len(ex.supporting_titles) >= 2
    ]
    num_to_convert = int(round(len(examples) * abstention_ratio))
    chosen = set(rng.sample(eligible_indices, min(num_to_convert, len(eligible_indices))))

    updated: list[MultiHopExample] = []
    for idx, ex in enumerate(examples):
        if idx not in chosen:
            updated.append(ex)
            continue
        withheld = (ex.supporting_titles[-1],)
        updated.append(
            MultiHopExample(
                sample_id=f"{ex.sample_id}_abstain",
                question=ex.question,
                answers=ex.answers,
                supporting_titles=ex.supporting_titles,
                num_hops=ex.num_hops,
                answerable=False,
                withheld_titles=withheld,
                dataset_name=ex.dataset_name,
                split=ex.split,
                question_type="missing_hop_abstention",
            )
        )
    return updated


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_corpus_jsonl(passages: Iterable[CorpusPassage], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen_titles: set[str] = set()
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for p in passages:
            norm_t = p.title.strip().lower()
            if not norm_t or norm_t in seen_titles:
                continue
            seen_titles.add(norm_t)
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def write_verl_parquet(examples: Sequence[MultiHopExample], output_path: Path) -> int:
    """Write `verl`-compatible `.parquet` dataset (with `.jsonl` companion for human inspection)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [ex.to_verl_row() for ex in examples]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, output_path)

    jsonl_mirror = output_path.with_suffix(".jsonl")
    with jsonl_mirror.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _load_frozen_corpus(corpus_path: Path) -> list[CorpusPassage]:
    passages: list[CorpusPassage] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            title = str(d.get("title", ""))
            text = str(d.get("text") or d.get("contents", ""))
            if text.startswith(title + "\n"):
                text = text[len(title) + 1 :]
            passages.append(
                CorpusPassage(
                    doc_id=str(d.get("id", f"frozen_{len(passages)}")),
                    title=title,
                    text=text,
                    source_dataset=str(d.get("source_dataset", "frozen")),
                )
            )
    return passages


def _load_frozen_parquet_examples(parquet_path: Path, raw_lookup: dict[str, tuple[str, ...]] | None = None) -> list[MultiHopExample]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    out: list[MultiHopExample] = []
    for r in rows:
        extra = r["extra_info"]
        gt = r["reward_model"]["ground_truth"]
        sid = str(extra["sample_id"])
        base_sid = re.sub(r"_abstain$", "", sid)
        targets = tuple(gt["target"])
        # Restore original gold answer aliases if frozen unanswerable row stored ["INSUFFICIENT_EVIDENCE"]
        if not bool(extra.get("answerable", True)) and raw_lookup and base_sid in raw_lookup:
            targets = raw_lookup[base_sid]
        out.append(
            MultiHopExample(
                sample_id=sid,
                question=str(extra["question"]),
                answers=targets,
                supporting_titles=tuple(extra.get("supporting_titles", [])),
                num_hops=int(extra.get("num_hops", 2)),
                answerable=bool(extra.get("answerable", True)),
                withheld_titles=tuple(extra.get("withheld_titles", [])),
                dataset_name=str(r["data_source"]),
                split=str(extra.get("split", "val")),
                question_type=str(extra.get("question_type", "bridge")),
            )
        )
    return out


def _convert_hf_item(
    item: dict[str, Any],
    split_name: str,
    ds_name: str,
    passages_out: list[CorpusPassage],
) -> MultiHopExample:
    ctx_titles = item["context"]["title"]
    ctx_sents = item["context"]["sentences"]
    for t, sents in zip(ctx_titles, ctx_sents):
        text = " ".join(s.strip() for s in sents if s.strip())
        if t and text:
            passages_out.append(
                CorpusPassage(
                    doc_id=f"{ds_name}_{len(passages_out)}",
                    title=t,
                    text=text,
                    source_dataset=ds_name,
                )
            )
    supp_titles = tuple(dict.fromkeys(item["supporting_facts"]["title"]))
    return MultiHopExample(
        sample_id=str(item["id"]),
        question=str(item["question"]).strip(),
        answers=(str(item["answer"]).strip(),),
        supporting_titles=supp_titles,
        num_hops=max(1, len(supp_titles)),
        answerable=True,
        dataset_name=ds_name,
        split=split_name,
        question_type=str(item.get("type", "bridge")),
    )


def load_huggingface_benchmarks(
    train_size: int = 4000,
    val_size: int = 1000,
    ood_size: int = 300,
    abstention_ratio: float = 0.15,
    seed: int = 42,
    freeze_base_dir: Path | None = None,
) -> tuple[list[CorpusPassage], dict[str, list[MultiHopExample]], dict[str, Any]]:
    """Download HotpotQA (ID) + 2WikiMultihopQA (OOD), preserving frozen IDs when `freeze_base_dir` is set."""
    from datasets import load_dataset

    passages: list[CorpusPassage] = []
    freeze_info: dict[str, Any] = {"freeze_base_dir": str(freeze_base_dir) if freeze_base_dir else None}

    if freeze_base_dir and (freeze_base_dir / "corpus.jsonl").exists():
        passages.extend(_load_frozen_corpus(freeze_base_dir / "corpus.jsonl"))

    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor")
    wiki2 = load_dataset("framolfese/2WikiMultihopQA", split="validation")

    # Lookup map to recover true gold answers for frozen abstention items during leakage audit
    raw_val_answers = {str(item["id"]): (str(item["answer"]).strip(),) for item in hotpot["validation"]}
    raw_ood_answers = {str(item["id"]): (str(item["answer"]).strip(),) for item in wiki2}

    # 1. Train split (preserved verbatim if frozen train.parquet exists, else sampled with `seed`)
    if freeze_base_dir and (freeze_base_dir / "train.parquet").exists():
        raw_train_answers = {str(item["id"]): (str(item["answer"]).strip(),) for item in hotpot["train"]}
        train_examples = _load_frozen_parquet_examples(freeze_base_dir / "train.parquet", raw_train_answers)
        freeze_info["train_frozen_preserved"] = len(train_examples)
    else:
        rng = random.Random(seed)
        train_idx = list(range(len(hotpot["train"])))
        rng.shuffle(train_idx)
        raw_train = [_convert_hf_item(hotpot["train"][i], "train", "hotpotqa", passages) for i in train_idx[:train_size]]
        train_examples = inject_missing_hop_abstentions(raw_train, abstention_ratio=abstention_ratio, seed=seed)

    # 2. Val split: preserve frozen 300 IDs + abstention labels, then append additional unique samples up to `val_size`
    if freeze_base_dir and (freeze_base_dir / "val.parquet").exists():
        frozen_val = _load_frozen_parquet_examples(freeze_base_dir / "val.parquet", raw_val_answers)
        frozen_base_ids = {re.sub(r"_abstain$", "", ex.sample_id) for ex in frozen_val}
        needed = max(0, val_size - len(frozen_val))
        rng_ext = random.Random(seed + 101)
        remaining_indices = [
            i for i in range(len(hotpot["validation"])) if str(hotpot["validation"][i]["id"]) not in frozen_base_ids
        ]
        rng_ext.shuffle(remaining_indices)
        extra_raw = [
            _convert_hf_item(hotpot["validation"][i], "val", "hotpotqa", passages)
            for i in remaining_indices[:needed]
        ]
        extra_val = inject_missing_hop_abstentions(extra_raw, abstention_ratio=abstention_ratio, seed=seed + 101)
        val_examples = frozen_val + extra_val
        freeze_info["val_frozen_preserved"] = len(frozen_val)
        freeze_info["val_appended"] = len(extra_val)
    else:
        rng_val = random.Random(seed)
        val_idx = list(range(len(hotpot["validation"])))
        rng_val.shuffle(val_idx)
        raw_val = [
            _convert_hf_item(hotpot["validation"][i], "val", "hotpotqa", passages) for i in val_idx[:val_size]
        ]
        val_examples = inject_missing_hop_abstentions(raw_val, abstention_ratio=abstention_ratio, seed=seed + 1)

    # 3. 2WikiMultihopQA OOD split: verify and preserve frozen IDs
    if freeze_base_dir and (freeze_base_dir / "test_ood.parquet").exists():
        frozen_ood = _load_frozen_parquet_examples(freeze_base_dir / "test_ood.parquet", raw_ood_answers)
        wiki_id_set = {str(item["id"]) for item in wiki2}
        ood_base_ids = [re.sub(r"_abstain$", "", ex.sample_id) for ex in frozen_ood]
        matched_ids = sum(1 for bid in ood_base_ids if bid in wiki_id_set)
        ood_examples = frozen_ood
        freeze_info["ood_frozen_preserved"] = len(frozen_ood)
        freeze_info["ood_ids_verified_in_2wiki"] = matched_ids
    else:
        rng_ood = random.Random(seed)
        ood_idx = list(range(len(wiki2)))
        rng_ood.shuffle(ood_idx)
        raw_ood = [
            _convert_hf_item(wiki2[i], "test_ood", "2wikimultihop_ood", passages) for i in ood_idx[:ood_size]
        ]
        ood_examples = inject_missing_hop_abstentions(raw_ood, abstention_ratio=abstention_ratio, seed=seed + 2)

    return passages, {"train": train_examples, "val": val_examples, "test_ood": ood_examples}, freeze_info


def build_dataset_artifacts(
    output_dir: Path,
    source: str = "mock",
    train_size: int = 4000,
    val_size: int = 1000,
    ood_size: int = 300,
    abstention_ratio: float = 0.15,
    seed: int = 42,
    freeze_base_dir: Path | None = None,
    audit_action: AuditAction = "exclude",
    paired_eval_size: int = 50,
) -> dict[str, object]:
    """Build corpus JSONL, audited Parquet splits, paired-50 benchmark, and SHA256 integrity manifest."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory '{output_dir}' already exists and is non-empty.")
    output_dir.mkdir(parents=True, exist_ok=True)

    if source == "mock":
        passages, all_examples = build_mock_corpus_and_examples()
        splits = {
            "train": [e for e in all_examples if e.split == "train"],
            "val": [e for e in all_examples if e.split == "val"],
            "test_ood": [e for e in all_examples if e.split == "test_ood"],
        }
        freeze_info: dict[str, Any] = {"mode": "mock"}
    elif source == "huggingface":
        passages, splits, freeze_info = load_huggingface_benchmarks(
            train_size=train_size,
            val_size=val_size,
            ood_size=ood_size,
            abstention_ratio=abstention_ratio,
            seed=seed,
            freeze_base_dir=freeze_base_dir,
        )
    else:
        raise ValueError(f"Unsupported source: {source}")

    corpus_path = output_dir / "corpus.jsonl"
    num_docs = write_corpus_jsonl(passages, corpus_path)
    bm25 = BM25Index.from_jsonl(corpus_path)

    # Run deterministic abstention leakage audit across all splits
    audit_reports: dict[str, Any] = {}
    audited_splits: dict[str, list[MultiHopExample]] = {}
    for split_name, ex_list in splits.items():
        cleaned, rep = audit_abstention_leakage(ex_list, passages, index=bm25, action=audit_action)
        audited_splits[split_name] = cleaned
        audit_reports[split_name] = rep

    # Construct 50-question paired full-vs-masked benchmark from clean val items
    paired_full, paired_masked = build_paired_abstention_examples(
        audited_splits["val"],
        passages,
        index=bm25,
        n_pairs=paired_eval_size,
        seed=seed,
    )
    audited_splits["paired_50_full"] = paired_full
    audited_splits["paired_50_masked"] = paired_masked

    audit_path = output_dir / "audit_report.json"
    audit_path.write_text(json.dumps(audit_reports, indent=2, ensure_ascii=False), encoding="utf-8")

    split_meta: dict[str, dict[str, object]] = {}
    for split_name, ex_list in audited_splits.items():
        pq_path = output_dir / f"{split_name}.parquet"
        n_rows = write_verl_parquet(ex_list, pq_path)
        split_meta[split_name] = {
            "num_examples": n_rows,
            "num_answerable": sum(1 for e in ex_list if e.answerable),
            "num_unanswerable": sum(1 for e in ex_list if not e.answerable),
            "parquet_file": pq_path.name,
            "sha256": _sha256_file(pq_path),
        }

    manifest = {
        "source": source,
        "seed": seed,
        "abstention_ratio": abstention_ratio,
        "audit_action": audit_action,
        "freeze_info": freeze_info,
        "corpus": {
            "file": corpus_path.name,
            "num_passages": num_docs,
            "sha256": _sha256_file(corpus_path),
        },
        "audit_report": {
            "file": audit_path.name,
            "sha256": _sha256_file(audit_path),
        },
        "splits": split_meta,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen, audited HopSearch-RL corpus and verl Parquet datasets.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", choices=["mock", "huggingface"], default="mock")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--ood-size", type=int, default=300)
    parser.add_argument("--abstention-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-base-dir", type=Path, default=None)
    parser.add_argument("--audit-action", choices=["exclude", "relabel", "report_only"], default="exclude")
    parser.add_argument("--paired-eval-size", type=int, default=50)
    args = parser.parse_args()

    manifest = build_dataset_artifacts(
        output_dir=args.output_dir,
        source=args.source,
        train_size=args.train_size,
        val_size=args.val_size,
        ood_size=args.ood_size,
        abstention_ratio=args.abstention_ratio,
        seed=args.seed,
        freeze_base_dir=args.freeze_base_dir,
        audit_action=args.audit_action,
        paired_eval_size=args.paired_eval_size,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
