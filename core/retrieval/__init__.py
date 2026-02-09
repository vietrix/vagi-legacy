"""Retrieval components for vAGI foundation/runtime layers."""

from .index import InMemoryRetrievalIndex, RetrievedChunk

__all__ = [
    "RetrievedChunk",
    "InMemoryRetrievalIndex",
]
