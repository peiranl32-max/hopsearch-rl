"""Retrieval index engine supporting zero-dependency Okapi BM25 and optional Dense FAISS + RRF.

Supports per-query `exclude_titles` filtering so missing-hop abstention rollouts can cleanly
mask target bridge documents at query time without mutating or duplicating the global index.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    title: str
    text: str
    score: float

    def to_search_r1_dict(self) -> dict[str, Any]:
        return {
            "document": {
                "id": self.doc_id,
                "title": self.title,
                "contents": f"{self.title}\n{self.text}",
            },
            "score": round(float(self.score), 6),
        }


def format_hits_as_observation(hits: Sequence[RetrievalHit]) -> str:
    """Format retrieved passages into `<information>...</information>` block for trajectory prompt."""
    if not hits:
        return "<information>No relevant documents found.</information>"
    lines: list[str] = ["<information>"]
    for idx, hit in enumerate(hits, start=1):
        lines.append(f"[Doc {idx}] Title: {hit.title}\n{hit.text}")
    lines.append("</information>")
    return "\n".join(lines)


class BM25Index:
    """Fast inverted-index Okapi BM25 retriever with per-query title exclusion support."""

    def __init__(self, docs: Sequence[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.num_docs = len(self.docs)

        self.doc_lens: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.idf: dict[str, float] = {}

        total_len = 0
        for doc_idx, doc in enumerate(self.docs):
            content = doc.get("contents") or f"{doc.get('title', '')}\n{doc.get('text', '')}"
            tokens = _tokenize(content)
            d_len = len(tokens)
            self.doc_lens.append(d_len)
            total_len += d_len
            tf_counts = Counter(tokens)
            for term, freq in tf_counts.items():
                self.postings[term].append((doc_idx, freq))

        self.avgdl = (total_len / self.num_docs) if self.num_docs > 0 else 1.0
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    @classmethod
    def from_jsonl(cls, corpus_path: Path) -> "BM25Index":
        docs: list[dict[str, Any]] = []
        with corpus_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line))
        return cls(docs)

    def search(
        self,
        query: str,
        topk: int = 3,
        exclude_titles: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        if self.num_docs == 0 or topk <= 0:
            return []

        excluded_norm = {t.strip().lower() for t in (exclude_titles or ()) if t.strip()}
        q_terms = _tokenize(query)
        if not q_terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        hits: list[RetrievalHit] = []
        for doc_idx, sc in ranked:
            doc = self.docs[doc_idx]
            title = str(doc.get("title", ""))
            if title.strip().lower() in excluded_norm:
                continue
            text = str(doc.get("text") or doc.get("contents", ""))
            if text.startswith(title + "\n"):
                text = text[len(title) + 1 :]
            hits.append(
                RetrievalHit(
                    doc_id=str(doc.get("id", doc_idx)),
                    title=title,
                    text=text,
                    score=sc,
                )
            )
            if len(hits) >= topk:
                break
        return hits

    def batch_search(
        self,
        queries: Sequence[str],
        topk: int = 3,
        exclude_titles_per_query: Sequence[Sequence[str]] | None = None,
    ) -> list[list[RetrievalHit]]:
        results: list[list[RetrievalHit]] = []
        for i, q in enumerate(queries):
            excl = exclude_titles_per_query[i] if exclude_titles_per_query else None
            results.append(self.search(q, topk=topk, exclude_titles=excl))
        return results
