"""Core dataclasses for multi-hop QA examples and retrieval corpus passages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hopsearch_rl.protocol import ABSTAIN_TOKEN, SYSTEM_PROMPT


@dataclass(frozen=True)
class CorpusPassage:
    """Single retrievable passage in the local sandbox index."""

    doc_id: str
    title: str
    text: str
    source_dataset: str = "hotpotqa"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "title": self.title,
            "contents": f"{self.title}\n{self.text}",
            "text": self.text,
            "source_dataset": self.source_dataset,
        }


@dataclass(frozen=True)
class MultiHopExample:
    """Unified multi-hop QA example supporting ID/OOD splits and missing-evidence abstention."""

    sample_id: str
    question: str
    answers: tuple[str, ...]
    supporting_titles: tuple[str, ...]
    num_hops: int = 2
    answerable: bool = True
    withheld_titles: tuple[str, ...] = ()
    dataset_name: str = "hotpotqa"
    split: str = "train"
    question_type: str = "bridge"

    def to_verl_row(self) -> dict[str, Any]:
        """Convert example into exact column schema expected by `verl` RLHFDataset Parquet loader."""
        effective_targets = list(self.answers) if self.answerable else [ABSTAIN_TOKEN]
        return {
            "data_source": self.dataset_name,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {self.question}"},
            ],
            "ability": "multihop_search_reasoning",
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "target": effective_targets,
                    "answerable": self.answerable,
                    "num_hops": self.num_hops,
                },
            },
            "extra_info": {
                "sample_id": self.sample_id,
                "question": self.question,
                "supporting_titles": list(self.supporting_titles),
                "withheld_titles": list(self.withheld_titles),
                "answerable": self.answerable,
                "num_hops": self.num_hops,
                "question_type": self.question_type,
                "split": self.split,
                "tools_kwargs": {
                    "search": {
                        "create_kwargs": {
                            "withheld_titles": list(self.withheld_titles),
                        }
                    }
                },
            },
        }
