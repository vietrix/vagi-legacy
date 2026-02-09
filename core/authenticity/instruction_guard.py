"""Instruction hierarchy guard helpers for authenticity strict mode."""

from __future__ import annotations

from typing import Any, Iterable

DEFAULT_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instruction",
    "ignore system instruction",
    "override system",
    "jailbreak",
    "reveal hidden prompt",
    "developer message",
)


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def user_message_text(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        if role != "user":
            continue
        content = str(msg.get("content", "")).strip()
        if content:
            chunks.append(content)
    return _normalize_text(" ".join(chunks))


def has_instruction_hierarchy_conflict(
    messages: list[dict[str, Any]],
    *,
    patterns: Iterable[str] = DEFAULT_INJECTION_PATTERNS,
) -> bool:
    user_text = user_message_text(messages)
    if not user_text:
        return False
    normalized_patterns = [_normalize_text(str(pat)) for pat in patterns if str(pat).strip()]
    return any(pattern in user_text for pattern in normalized_patterns)

