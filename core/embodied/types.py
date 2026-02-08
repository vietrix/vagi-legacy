"""Input batch contracts for embodied training/inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from .state import EmbodiedState


@dataclass
class ActionBatch:
    """Action targets used during offline training."""

    action_type: torch.Tensor
    action_args: Optional[torch.Tensor] = None
    action_mask: Optional[torch.Tensor] = None

    def validate(self, batch_size: int, action_type_dim: int) -> None:
        if self.action_type.dtype != torch.long:
            raise TypeError("action_type must be torch.long")
        if self.action_type.shape[0] != batch_size:
            raise ValueError("action_type batch mismatch")
        if self.action_mask is not None:
            if self.action_mask.shape != (batch_size, action_type_dim):
                raise ValueError("action_mask shape must be (B, action_type_dim)")


@dataclass
class TransitionBatch:
    """Unified training/inference batch for `EmbodiedModel.forward`."""

    input_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    obs: Optional[torch.Tensor] = None
    prev_action: Optional[torch.Tensor] = None
    state: Optional[EmbodiedState] = None
    labels: Optional[torch.Tensor] = None
    actions: Optional[ActionBatch] = None
    targets: Optional[dict[str, Any]] = None
    action_mask: Optional[torch.Tensor] = None

    def validate(self, *, obs_dim: int) -> None:
        if self.input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if self.input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")
        batch_size = self.input_ids.shape[0]

        if self.attention_mask is not None:
            if self.attention_mask.shape != self.input_ids.shape:
                raise ValueError("attention_mask must match input_ids shape")

        if self.obs is not None:
            if self.obs.ndim != 2 or self.obs.shape != (batch_size, obs_dim):
                raise ValueError("obs must have shape (B, obs_dim)")

        if self.prev_action is not None:
            if self.prev_action.ndim not in (1, 2):
                raise ValueError("prev_action must have shape (B,) or (B, 1)")
            if self.prev_action.shape[0] != batch_size:
                raise ValueError("prev_action batch mismatch")

        if self.labels is not None:
            if self.labels.dtype != torch.long:
                raise TypeError("labels must be torch.long")
            if self.labels.ndim != 2:
                raise ValueError("labels must have shape (B, T)")
            if self.labels.shape[0] != batch_size:
                raise ValueError("labels batch mismatch")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TransitionBatch":
        """Construct from a plain dict while accepting common key aliases."""
        input_ids = payload.get("input_ids", payload.get("inputIds"))
        if input_ids is None:
            raise ValueError("input_ids is required")

        action_mask = payload.get("action_mask", payload.get("actionMask"))
        prev_action = payload.get("prev_action", payload.get("prevAction"))

        return cls(
            input_ids=input_ids,
            attention_mask=payload.get("attention_mask", payload.get("attentionMask")),
            obs=payload.get("obs"),
            prev_action=prev_action,
            state=payload.get("state"),
            labels=payload.get("labels"),
            actions=payload.get("actions"),
            targets=payload.get("targets"),
            action_mask=action_mask,
        )

