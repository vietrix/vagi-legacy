"""Lightweight in-memory retrieval index for vAGI tool/RAG loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


def _tokenize(text: str) -> set[str]:
    return {tok.strip().lower() for tok in text.split() if tok.strip()}


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DocRecord:
    chunk_id: str
    text: str
    tokens: set[str]
    metadata: dict[str, Any]


class InMemoryRetrievalIndex:
    """Simple lexical retrieval baseline used for local-first experiments."""

    def __init__(self) -> None:
        self._records: list[_DocRecord] = []

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()

    def add_document(self, chunk_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        if not chunk_id:
            raise ValueError("chunk_id must be non-empty")
        if not text:
            raise ValueError("text must be non-empty")
        self._records.append(
            _DocRecord(
                chunk_id=chunk_id,
                text=text,
                tokens=_tokenize(text),
                metadata=dict(metadata or {}),
            )
        )

    def add_documents(self, docs: Iterable[tuple[str, str, dict[str, Any] | None]]) -> None:
        for chunk_id, text, metadata in docs:
            self.add_document(chunk_id, text, metadata)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not query:
            return []
        if top_k <= 0:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scored: list[RetrievedChunk] = []
        for rec in self._records:
            overlap = query_tokens.intersection(rec.tokens)
            if not overlap:
                continue
            union = query_tokens.union(rec.tokens)
            score = float(len(overlap)) / float(max(1, len(union)))
            scored.append(
                RetrievedChunk(
                    chunk_id=rec.chunk_id,
                    text=rec.text,
                    score=score,
                    metadata=dict(rec.metadata),
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]
