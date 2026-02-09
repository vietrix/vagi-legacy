"""Checkpoint schema helpers for vAGI foundation training stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch


@dataclass
class FoundationCheckpointMeta:
    checkpoint_version: str = "1.0.0"
    model_family: str = "vAGI"
    model_id: str = "vAGI-foundation-v1"
    training_stage: str = "pretrain"
    tokenizer_sha: str = ""
    data_manifest_sha: str = ""
    eval_manifest_sha: str = ""
    seed: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FoundationCheckpointMeta":
        data = dict(payload)
        if "notes" not in data or data["notes"] is None:
            data["notes"] = {}
        return cls(**data)


def save_foundation_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    config_dict: dict[str, Any],
    meta: FoundationCheckpointMeta,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler_state: Optional[dict[str, Any]] = None,
    step: int = 0,
    extra_state: Optional[dict[str, Any]] = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "meta": asdict(meta),
        "config": config_dict,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state": scheduler_state or {},
        "step": int(step),
        "extra_state": extra_state or {},
    }
    torch.save(payload, out)
    return out


def load_foundation_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    meta = FoundationCheckpointMeta.from_dict(payload.get("meta", {}))
    payload["meta"] = meta
    return payload
