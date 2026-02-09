"""Runtime/state/data contracts for the vAGI foundation core."""

from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass
class AuthenticResponseMeta:
    """Authenticity metadata attached to chat/eval outputs."""

    confidence: float
    uncertainty: float
    abstained: bool = False
    abstain_reason: str = ""
    citation_ids: list[str] = field(default_factory=list)
    evidence_score: float = 0.0
    policy_tags: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        if float(self.uncertainty) < 0.0:
            raise ValueError("uncertainty must be >= 0")
        if not (0.0 <= float(self.evidence_score) <= 1.0):
            raise ValueError("evidence_score must be in [0, 1]")
        if self.abstained and not self.abstain_reason:
            raise ValueError("abstain_reason is required when abstained is true")
        if not isinstance(self.citation_ids, list):
            raise TypeError("citation_ids must be a list of strings")
        if not isinstance(self.policy_tags, list):
            raise TypeError("policy_tags must be a list of strings")
        for cid in self.citation_ids:
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError("citation_ids must contain non-empty strings")
        for tag in self.policy_tags:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("policy_tags must contain non-empty strings")

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "confidence": float(self.confidence),
            "uncertainty": float(self.uncertainty),
            "abstained": bool(self.abstained),
            "abstain_reason": str(self.abstain_reason),
            "citation_ids": [str(x) for x in self.citation_ids],
            "evidence_score": float(self.evidence_score),
            "policy_tags": [str(x) for x in self.policy_tags],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AuthenticResponseMeta":
        value = cls(
            confidence=float(payload.get("confidence", 0.0)),
            uncertainty=float(payload.get("uncertainty", 0.0)),
            abstained=bool(payload.get("abstained", False)),
            abstain_reason=str(payload.get("abstain_reason", "")),
            citation_ids=[str(x) for x in payload.get("citation_ids", []) or []],
            evidence_score=float(payload.get("evidence_score", 0.0)),
            policy_tags=[str(x) for x in payload.get("policy_tags", []) or []],
        )
        value.validate()
        return value


@dataclass
class AuthenticEvalBatch:
    """Batch contract for authenticity-specific evaluation."""

    prompt_ids: torch.Tensor
    reference_labels: Optional[torch.Tensor] = None
    factual_mask: Optional[torch.Tensor] = None
    confidence_targets: Optional[torch.Tensor] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.prompt_ids.dtype != torch.long:
            raise TypeError("prompt_ids must be torch.long")
        if self.prompt_ids.ndim != 2:
            raise ValueError("prompt_ids must have shape (B, T)")
        batch_size, seq_len = self.prompt_ids.shape
        if self.reference_labels is not None:
            if self.reference_labels.dtype != torch.long:
                raise TypeError("reference_labels must be torch.long")
            if self.reference_labels.shape != self.prompt_ids.shape:
                raise ValueError("reference_labels must match prompt_ids shape")
        if self.factual_mask is not None:
            if self.factual_mask.shape != self.prompt_ids.shape:
                raise ValueError("factual_mask must match prompt_ids shape")
        if self.confidence_targets is not None:
            if self.confidence_targets.ndim not in (1, 2):
                raise ValueError("confidence_targets must have shape (B,) or (B, 1)")
            if self.confidence_targets.shape[0] != batch_size:
                raise ValueError("confidence_targets batch dimension mismatch")
        if seq_len <= 0:
            raise ValueError("sequence length must be > 0")
