import pytest

from core.retrieval import InMemoryRetrievalIndex
from core.tools import ToolCall, ToolDefinition, ToolExecutor, ToolRegistry


def _meta(source_id: str) -> dict[str, str]:
    return {
        "source_id": source_id,
        "source_url": "docs/example.md",
        "license": "internal-repo",
        "sha256": "a" * 64,
        "timestamp": "1700000000",
    }


def test_retrieval_index_search_ranks_by_overlap() -> None:
    index = InMemoryRetrievalIndex()
    index.add_document("a", "vAGI foundation model training", _meta("a"))
    index.add_document("b", "safety evaluation gating", _meta("b"))
    index.add_document("c", "foundation training pipeline", _meta("c"))

    result = index.search("foundation training", top_k=2)
    assert len(result) == 2
    assert result[0].chunk_id in {"a", "c"}
    assert result[0].score >= result[1].score
    assert "source_id" in result[0].metadata


def test_retrieval_index_requires_provenance_metadata() -> None:
    index = InMemoryRetrievalIndex()
    with pytest.raises(ValueError):
        index.add_document("x", "text without metadata")
    with pytest.raises(ValueError):
        index.add_document(
            "y",
            "text with invalid sha",
            {
                "source_id": "y",
                "source_url": "docs/example.md",
                "license": "internal-repo",
                "sha256": "bad",
                "timestamp": "1700000000",
            },
        )


def test_tool_registry_and_executor_contract() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="echo",
            description="Echo arguments.",
            handler=lambda args: {"echo": args.get("text", "")},
        )
    )

    with pytest.raises(ValueError):
        registry.register(
            ToolDefinition(
                name="echo",
                description="Duplicate",
                handler=lambda args: args,
            )
        )

    executor = ToolExecutor(registry=registry, allowlist={"echo"})
    ok = executor.execute(ToolCall(tool_name="echo", arguments={"text": "vAGI"}))
    assert ok.success is True
    assert ok.output["echo"] == "vAGI"

    blocked = ToolExecutor(registry=registry, allowlist={"other"}).execute(ToolCall(tool_name="echo"))
    assert blocked.success is False
    assert "allowlist" in str(blocked.error)


def test_tool_executor_error_path() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="boom",
            description="Raise error.",
            handler=lambda args: (_ for _ in ()).throw(RuntimeError("bad tool")),
        )
    )
    result = ToolExecutor(registry=registry).execute(ToolCall(tool_name="boom"))
    assert result.success is False
    assert "bad tool" in str(result.error)
