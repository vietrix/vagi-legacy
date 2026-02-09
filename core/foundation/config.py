"""Configuration contract for the vAGI foundation core."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from ..architecture.config import MLAConfig, MoEConfig, VAGIv2Config


def _default_v2() -> VAGIv2Config:
    mla = MLAConfig(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=32,
        kv_latent_dim=128,
        q_latent_dim=256,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        max_position_embeddings=8192,
    )
    moe = MoEConfig(
        hidden_size=256,
        intermediate_size=1024,
        num_experts=8,
        num_shared_experts=1,
        num_experts_per_tok=2,
    )
    return VAGIv2Config(
        hidden_size=256,
        num_hidden_layers=4,
        vocab_size=32000,
        mla=mla,
        moe=moe,
    )


@dataclass
class FoundationConfig:
    """Canonical configuration for vAGI foundation model."""

    model_id: str = "vAGI-foundation-v1"
    model_family: str = "vAGI"
    dense_first: bool = True
    enable_multimodal: bool = False
    max_text_length: int = 8192
    v2: VAGIv2Config = field(default_factory=_default_v2)

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if not self.model_family:
            raise ValueError("model_family must be non-empty")
        if self.max_text_length <= 0:
            raise ValueError("max_text_length must be > 0")
        if self.dense_first:
            self._force_dense_mode()
        # Keep backbone position bound aligned with foundation bound.
        self.v2.mla.max_position_embeddings = max(
            int(self.v2.mla.max_position_embeddings),
            int(self.max_text_length),
        )

    def _force_dense_mode(self) -> None:
        # Dense-first mode keeps MoE API but collapses routed experts to one.
        self.v2.moe.num_experts = 1
        self.v2.moe.num_shared_experts = 1
        self.v2.moe.num_experts_per_tok = 1

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["v2"] = asdict(self.v2)
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "FoundationConfig":
        data = dict(payload)
        v2_data = data.pop("v2", None)
        if isinstance(v2_data, dict):
            mla = v2_data.pop("mla", None)
            moe = v2_data.pop("moe", None)
            if isinstance(mla, dict):
                v2_data["mla"] = MLAConfig(**mla)
            if isinstance(moe, dict):
                v2_data["moe"] = MoEConfig(**moe)
            data["v2"] = VAGIv2Config(**v2_data)
        return cls(**data)

    @classmethod
    def from_v2(
        cls,
        v2: VAGIv2Config,
        *,
        model_id: str = "vAGI-foundation-v1",
        model_family: str = "vAGI",
        dense_first: bool = True,
        enable_multimodal: bool = False,
        max_text_length: int | None = None,
    ) -> "FoundationConfig":
        copied = deepcopy(v2)
        max_len = int(max_text_length or copied.mla.max_position_embeddings)
        return cls(
            model_id=model_id,
            model_family=model_family,
            dense_first=dense_first,
            enable_multimodal=enable_multimodal,
            max_text_length=max_len,
            v2=copied,
        )
