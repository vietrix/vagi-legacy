"""State container for embodied/stateful inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch


CachePair = tuple[torch.Tensor, torch.Tensor]


@dataclass
class EmbodiedState:
    """Runtime state for `EmbodiedModel`."""

    past_key_values: Optional[list[CachePair]]
    memory_slots: torch.Tensor
    timestep: int
    env_latent: torch.Tensor

    def to(self, device: torch.device | str) -> "EmbodiedState":
        cache = None
        if self.past_key_values is not None:
            cache = [(k.to(device), v.to(device)) for k, v in self.past_key_values]
        return EmbodiedState(
            past_key_values=cache,
            memory_slots=self.memory_slots.to(device),
            timestep=int(self.timestep),
            env_latent=self.env_latent.to(device),
        )

    def clone(self) -> "EmbodiedState":
        cache = None
        if self.past_key_values is not None:
            cache = [(k.clone(), v.clone()) for k, v in self.past_key_values]
        return EmbodiedState(
            past_key_values=cache,
            memory_slots=self.memory_slots.clone(),
            timestep=int(self.timestep),
            env_latent=self.env_latent.clone(),
        )

    def detach(self) -> "EmbodiedState":
        cache = None
        if self.past_key_values is not None:
            cache = [(k.detach(), v.detach()) for k, v in self.past_key_values]
        return EmbodiedState(
            past_key_values=cache,
            memory_slots=self.memory_slots.detach(),
            timestep=int(self.timestep),
            env_latent=self.env_latent.detach(),
        )

    def repeat_interleave(self, repeats: int) -> "EmbodiedState":
        if repeats <= 0:
            raise ValueError("repeats must be > 0")
        cache = None
        if self.past_key_values is not None:
            cache = [
                (k.repeat_interleave(repeats, dim=0), v.repeat_interleave(repeats, dim=0))
                for k, v in self.past_key_values
            ]
        return EmbodiedState(
            past_key_values=cache,
            memory_slots=self.memory_slots.repeat_interleave(repeats, dim=0),
            timestep=int(self.timestep),
            env_latent=self.env_latent.repeat_interleave(repeats, dim=0),
        )

    def select(self, indices: torch.Tensor) -> "EmbodiedState":
        if indices.dtype != torch.long:
            raise TypeError("indices must be torch.long")
        cache = None
        if self.past_key_values is not None:
            cache = [(k.index_select(0, indices), v.index_select(0, indices)) for k, v in self.past_key_values]
        return EmbodiedState(
            past_key_values=cache,
            memory_slots=self.memory_slots.index_select(0, indices),
            timestep=int(self.timestep),
            env_latent=self.env_latent.index_select(0, indices),
        )

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "memory_slots": self.memory_slots,
            "timestep": int(self.timestep),
            "env_latent": self.env_latent,
            "past_key_values": None,
        }
        if self.past_key_values is not None:
            payload["past_key_values"] = [
                {"k": k, "v": v}
                for k, v in self.past_key_values
            ]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EmbodiedState":
        cache_payload = payload.get("past_key_values")
        cache = None
        if cache_payload is not None:
            cache = [(entry["k"], entry["v"]) for entry in cache_payload]
        return cls(
            past_key_values=cache,
            memory_slots=payload["memory_slots"],
            timestep=int(payload["timestep"]),
            env_latent=payload["env_latent"],
        )

