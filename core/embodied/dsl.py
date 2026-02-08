"""Constrained action decoding for embodied code tasks."""

from __future__ import annotations

import string
from typing import Iterable

import torch

try:
    from envs.code_env.actions import parse_action
except Exception:  # pragma: no cover
    parse_action = None  # type: ignore[assignment]


class ConstrainedActionDecoder:
    """Decode `action_type + action_args` into valid action DSL strings."""

    def __init__(
        self,
        action_types: Iterable[str],
        default_paths: Iterable[str],
    ) -> None:
        self.action_types = tuple(action_types)
        self.default_paths = tuple(default_paths)
        if not self.action_types:
            raise ValueError("action_types must not be empty")
        if not self.default_paths:
            raise ValueError("default_paths must not be empty")

    def decode(
        self,
        action_type_id: int,
        arg_token_ids: list[int],
        *,
        env_name: str = "codeenv",
    ) -> str:
        """Decode an action into constrained DSL."""
        action_name = self.action_types[action_type_id % len(self.action_types)]
        env_key = env_name.strip().lower()
        if env_key == "toyenv":
            return action_name

        if action_name == "RUN_TESTS":
            return "RUN_TESTS()"
        if action_name == "PLAN_READ_ERRORS":
            return "PLAN_READ_ERRORS()"
        if action_name == "PLAN_LOCATE_SOURCE":
            return "PLAN_LOCATE_SOURCE()"
        if action_name == "PLAN_PATCH":
            return "PLAN_PATCH()"
        if action_name == "PLAN_VERIFY":
            return "PLAN_VERIFY()"

        path = self._choose_path(arg_token_ids)
        if action_name == "READ_FILE":
            return f'READ_FILE("{path}")'
        if action_name == "LIST_DIR":
            root = "." if path == "src/buggy.py" else path
            return f'LIST_DIR("{root}")'
        if action_name == "SEARCH":
            pattern = self._decode_pattern(arg_token_ids)
            return f'SEARCH("{pattern}")'
        if action_name == "APPLY_PATCH":
            diff = self._default_patch()
            return f'APPLY_PATCH("{path}", "{diff}")'
        return "RUN_TESTS()"

    def validate(self, action_text: str) -> bool:
        if parse_action is None:
            return bool(action_text.strip())
        try:
            parse_action(action_text)
            return True
        except Exception:
            return False

    def validate_batch(self, actions: list[str], device: torch.device) -> torch.Tensor:
        flags = [self.validate(item) for item in actions]
        return torch.tensor(flags, dtype=torch.bool, device=device)

    def _choose_path(self, arg_token_ids: list[int]) -> str:
        if not arg_token_ids:
            return self.default_paths[0]
        idx = int(sum(arg_token_ids)) % len(self.default_paths)
        return self.default_paths[idx]

    @staticmethod
    def _decode_pattern(arg_token_ids: list[int]) -> str:
        if not arg_token_ids:
            return "def "
        chars = []
        whitelist = set(string.ascii_letters + string.digits + " _./:-")
        for token in arg_token_ids[:24]:
            ch = chr(int(token) % 128)
            if ch in whitelist:
                chars.append(ch)
        text = "".join(chars).strip()
        if not text:
            return "def "
        return text.replace('"', "").replace("\\", "/")

    @staticmethod
    def _default_patch() -> str:
        old = "def add(a, b):\\n    return a - b"
        new = "def add(a, b):\\n    return a + b"
        return old + "\\n---\\n" + new

