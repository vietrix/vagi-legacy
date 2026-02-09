"""Tool execution wrapper with lightweight policy checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .registry import ToolRegistry


@dataclass
class ToolCall:
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    request_id: str = ""


@dataclass
class ToolExecutionResult:
    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    tool_name: str = ""
    request_id: str = ""


class ToolExecutor:
    """Executes registered tools with optional allowlist restrictions."""

    def __init__(self, registry: ToolRegistry, *, allowlist: Iterable[str] | None = None) -> None:
        self.registry = registry
        self.allowlist = None if allowlist is None else set(allowlist)

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        if not call.tool_name:
            return ToolExecutionResult(success=False, error="missing tool name")
        if self.allowlist is not None and call.tool_name not in self.allowlist:
            return ToolExecutionResult(
                success=False,
                error=f"tool blocked by allowlist: {call.tool_name}",
                tool_name=call.tool_name,
                request_id=call.request_id,
            )
        try:
            tool = self.registry.get(call.tool_name)
            output = tool.handler(dict(call.arguments))
            if not isinstance(output, dict):
                output = {"result": output}
            return ToolExecutionResult(
                success=True,
                output=output,
                tool_name=call.tool_name,
                request_id=call.request_id,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            return ToolExecutionResult(
                success=False,
                error=str(exc),
                tool_name=call.tool_name,
                request_id=call.request_id,
            )
