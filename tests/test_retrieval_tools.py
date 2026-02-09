import pytest

from core.retrieval import InMemoryRetrievalIndex
from core.tools import ToolCall, ToolDefinition, ToolExecutor, ToolRegistry


def test_retrieval_index_search_ranks_by_overlap() -> None:
    index = InMemoryRetrievalIndex()
    index.add_document("a", "vAGI foundation model training")
    index.add_document("b", "safety evaluation gating")
    index.add_document("c", "foundation training pipeline")

    result = index.search("foundation training", top_k=2)
    assert len(result) == 2
    assert result[0].chunk_id in {"a", "c"}
    assert result[0].score >= result[1].score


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
