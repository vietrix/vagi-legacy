"""Runtime/state/data contracts for the vAGI foundation core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

CachePair = tuple[torch.Tensor, torch.Tensor]


@dataclass
class FoundationState:
    """Minimal state contract for autoregressive decode."""

    past_key_values: Optional[list[CachePair]]
    timestep: int = 0

    def to(self, device: torch.device | str) -> "FoundationState":
        cache = None
        if self.past_key_values is not None:
            cache = [(k.to(device), v.to(device)) for k, v in self.past_key_values]
        return FoundationState(past_key_values=cache, timestep=int(self.timestep))

    def clone(self) -> "FoundationState":
        cache = None
        if self.past_key_values is not None:
            cache = [(k.clone(), v.clone()) for k, v in self.past_key_values]
        return FoundationState(past_key_values=cache, timestep=int(self.timestep))

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"timestep": int(self.timestep), "past_key_values": None}
        if self.past_key_values is not None:
            payload["past_key_values"] = [{"k": k, "v": v} for k, v in self.past_key_values]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FoundationState":
        raw = payload.get("past_key_values")
        cache = None
        if raw is not None:
            cache = [(entry["k"], entry["v"]) for entry in raw]
        return cls(past_key_values=cache, timestep=int(payload.get("timestep", 0)))


@dataclass
class FoundationPretrainBatch:
    """Batch contract for continued pretraining."""

    input_ids: torch.Tensor
    labels: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    state: Optional[FoundationState] = None

    def validate(self) -> None:
        if self.input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if self.input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")
        if self.labels is not None:
            if self.labels.dtype != torch.long:
                raise TypeError("labels must be torch.long")
            if self.labels.shape != self.input_ids.shape:
                raise ValueError("labels must match input_ids shape")
        if self.attention_mask is not None and self.attention_mask.shape != self.input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")


@dataclass
class FoundationPostTrainBatch:
    """Batch contract for post-training stages (SFT/DPO/RL style)."""

    input_ids: torch.Tensor
    labels: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    rewards: Optional[torch.Tensor] = None
    state: Optional[FoundationState] = None

    def validate(self) -> None:
        if self.input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if self.input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")
        if self.labels is not None and self.labels.shape != self.input_ids.shape:
            raise ValueError("labels must match input_ids shape")
        if self.rewards is not None:
            if self.rewards.ndim not in (1, 2):
                raise ValueError("rewards must have shape (B,) or (B, 1)")
            if self.rewards.shape[0] != self.input_ids.shape[0]:
                raise ValueError("rewards batch dimension mismatch")


@dataclass
class FoundationEvalBatch:
    """Batch contract for deterministic evaluation."""

    input_ids: torch.Tensor
    labels: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None

    def validate(self) -> None:
        if self.input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if self.input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")
        if self.labels is not None:
            if self.labels.dtype != torch.long:
                raise TypeError("labels must be torch.long")
            if self.labels.shape != self.input_ids.shape:
                raise ValueError("labels must match input_ids shape")
