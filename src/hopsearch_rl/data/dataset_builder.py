"""Dataset pipeline: converts multi-hop QA benchmarks into `verl` Parquet splits + retrieval corpus.

Supports:
1. `--source mock`: Offline deterministic smoke dataset (0 network dependency, runs in <1s).
2. `--source huggingface`: Downloads & subsamples standard multi-hop benchmarks:
   - ID Train / Val: `hotpotqa/hotpot_qa` (`distractor` config)
   - OOD Test: `framolfese/2WikiMultihopQA` or `dgslibisey/MuSiQue`
   - Deterministically converts `abstention_ratio` (default 15%) of >=2-hop examples into
     missing-hop unanswerable examples by withholding the final supporting document title.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Sequence

from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.data.schema import CorpusPassage, MultiHopExample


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
        # Withhold the final hop document so hop-1 succeeds, forcing the agent to search hop-2 and discover absence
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


def load_huggingface_benchmarks(
    train_size: int = 4000,
    val_size: int = 300,
    ood_size: int = 300,
    abstention_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[CorpusPassage], dict[str, list[MultiHopExample]]]:
    """Download HotpotQA (ID) + 2WikiMultihopQA (OOD) via HuggingFace `datasets`."""
    from datasets import load_dataset

    passages: list[CorpusPassage] = []
    splits: dict[str, list[MultiHopExample]] = {"train": [], "val": [], "test_ood": []}

    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor")
    rng = random.Random(seed)

    def _convert_hotpot_split(hf_split, max_n: int, split_name: str, ds_name: str) -> list[MultiHopExample]:
        indices = list(range(len(hf_split)))
        rng.shuffle(indices)
        out: list[MultiHopExample] = []
        for idx in indices[:max_n]:
            item = hf_split[idx]
            ctx_titles = item["context"]["title"]
            ctx_sents = item["context"]["sentences"]
            for t, sents in zip(ctx_titles, ctx_sents):
                text = " ".join(s.strip() for s in sents if s.strip())
                if t and text:
                    passages.append(
                        CorpusPassage(
                            doc_id=f"{ds_name}_{len(passages)}",
                            title=t,
                            text=text,
                            source_dataset=ds_name,
                        )
                    )
            supp_titles = tuple(dict.fromkeys(item["supporting_facts"]["title"]))
            out.append(
                MultiHopExample(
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
            )
        return out

    raw_train = _convert_hotpot_split(hotpot["train"], train_size, "train", "hotpotqa")
    raw_val = _convert_hotpot_split(hotpot["validation"], val_size, "val", "hotpotqa")
    splits["train"] = inject_missing_hop_abstentions(raw_train, abstention_ratio=abstention_ratio, seed=seed)
    splits["val"] = inject_missing_hop_abstentions(raw_val, abstention_ratio=abstention_ratio, seed=seed + 1)

    # Load 2WikiMultihopQA validation as zero-shot OOD evaluation split
    wiki2 = load_dataset("framolfese/2WikiMultihopQA", split="validation")
    raw_ood = _convert_hotpot_split(wiki2, ood_size, "test_ood", "2wikimultihop_ood")
    splits["test_ood"] = inject_missing_hop_abstentions(raw_ood, abstention_ratio=abstention_ratio, seed=seed + 2)
    return passages, splits


def build_dataset_artifacts(
    output_dir: Path,
    source: str = "mock",
    train_size: int = 4000,
    val_size: int = 300,
    ood_size: int = 300,
    abstention_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, object]:
    """Build corpus JSONL, train/val/test_ood Parquet files, and integrity manifest."""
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
    elif source == "huggingface":
        passages, splits = load_huggingface_benchmarks(
            train_size=train_size,
            val_size=val_size,
            ood_size=ood_size,
            abstention_ratio=abstention_ratio,
            seed=seed,
        )
    else:
        raise ValueError(f"Unsupported source: {source}")

    corpus_path = output_dir / "corpus.jsonl"
    num_docs = write_corpus_jsonl(passages, corpus_path)

    split_meta: dict[str, dict[str, object]] = {}
    for split_name, ex_list in splits.items():
        pq_path = output_dir / f"{split_name}.parquet"
        n_rows = write_verl_parquet(ex_list, pq_path)
        split_meta[split_name] = {
            "num_examples": n_rows,
            "num_unanswerable": sum(1 for e in ex_list if not e.answerable),
            "parquet_file": pq_path.name,
            "sha256": _sha256_file(pq_path),
        }

    manifest = {
        "source": source,
        "seed": seed,
        "abstention_ratio": abstention_ratio,
        "corpus": {
            "file": corpus_path.name,
            "num_passages": num_docs,
            "sha256": _sha256_file(corpus_path),
        },
        "splits": split_meta,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HopSearch-RL corpus and verl Parquet datasets.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", choices=["mock", "huggingface"], default="mock")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--ood-size", type=int, default=300)
    parser.add_argument("--abstention-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_dataset_artifacts(
        output_dir=args.output_dir,
        source=args.source,
        train_size=args.train_size,
        val_size=args.val_size,
        ood_size=args.ood_size,
        abstention_ratio=args.abstention_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
