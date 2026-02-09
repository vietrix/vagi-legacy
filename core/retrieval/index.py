"""Lightweight in-memory retrieval index for vAGI tool/RAG loops."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _tokenize(text: str) -> set[str]:
    return {tok.strip().lower() for tok in text.split() if tok.strip()}


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalMetadata:
    """Required provenance metadata for authenticity-aware retrieval."""

    source_id: str
    source_url: str
    license: str
    sha256: str
    timestamp: str

    def as_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "source_url": self.source_url,
            "license": self.license,
            "sha256": self.sha256,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_any(cls, payload: dict[str, Any] | "RetrievalMetadata") -> "RetrievalMetadata":
        if isinstance(payload, RetrievalMetadata):
            return payload
        if not isinstance(payload, dict):
            raise TypeError("metadata must be dict or RetrievalMetadata")
        required = ("source_id", "source_url", "license", "sha256", "timestamp")
        values: dict[str, str] = {}
        for key in required:
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"metadata.{key} must be a non-empty string")
            values[key] = value.strip()
        if not _SHA256_RE.match(values["sha256"].lower()):
            raise ValueError("metadata.sha256 must be a 64-character hex digest")
        # Accept unix epoch seconds or non-empty ISO-like timestamps.
        ts = values["timestamp"]
        if not (ts.isdigit() or "T" in ts):
            raise ValueError("metadata.timestamp must be unix seconds or ISO timestamp")
        return cls(**values)


@dataclass
class _DocRecord:
    chunk_id: str
    text: str
    tokens: set[str]
    metadata: RetrievalMetadata


class InMemoryRetrievalIndex:
    """Simple lexical retrieval baseline used for local-first experiments."""

    def __init__(self) -> None:
        self._records: list[_DocRecord] = []

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()

    def add_document(
        self,
        chunk_id: str,
        text: str,
        metadata: dict[str, Any] | RetrievalMetadata | None = None,
    ) -> None:
        if not chunk_id:
            raise ValueError("chunk_id must be non-empty")
        if not text:
            raise ValueError("text must be non-empty")
        if metadata is None:
            raise ValueError(
                "metadata is required and must include: "
                "source_id, source_url, license, sha256, timestamp"
            )
        meta = RetrievalMetadata.from_any(metadata)
        self._records.append(
            _DocRecord(
                chunk_id=chunk_id,
                text=text,
                tokens=_tokenize(text),
                metadata=meta,
            )
        )

    def add_documents(
        self,
        docs: Iterable[tuple[str, str, dict[str, Any] | RetrievalMetadata | None]],
    ) -> None:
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
                    metadata=rec.metadata.as_dict(),
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]
