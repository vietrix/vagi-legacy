"""Serving configuration for vAGI API."""

from __future__ import annotations

import os
from dataclasses import dataclass

from core.architecture.config import MLAConfig, MoEConfig, VAGIv2Config
from core.embodied import EmbodiedConfig


@dataclass
class ServeConfig:
    model_id: str = "vagi"
    device: str = "cpu"
    vocab_size: int = 256
    hidden_size: int = 128
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 4
    mlp_ratio: float = 4.0
    max_seq_len: int = 256
    obs_dim: int = 16
    obs_tokens: int = 2
    action_dim: int = 8
    memory_slots: int = 4
    dropout: float = 0.1
    use_world_pred: bool = False
    world_model_horizon: int = 1
    use_uncertainty: bool = False
    action_arg_vocab: int = 256
    action_arg_length: int = 64
    risk_mode: str = "standard"
    max_consecutive_env_errors: int = 3
    audit_max_records: int = 5000

    def build_model_config(self) -> EmbodiedConfig:
        head_dim = max(1, self.hidden_size // max(1, self.n_heads))
        rope_dim = max(1, head_dim // 2)
        nope_dim = max(1, head_dim - rope_dim)

        v2 = VAGIv2Config(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.n_layers,
            vocab_size=self.vocab_size,
            mla=MLAConfig(
                hidden_size=self.hidden_size,
                num_attention_heads=self.n_heads,
                num_key_value_heads=self.n_kv_heads,
                head_dim=head_dim,
                kv_latent_dim=max(16, self.hidden_size // 2),
                q_latent_dim=max(16, self.hidden_size),
                qk_rope_head_dim=rope_dim,
                qk_nope_head_dim=nope_dim,
                max_position_embeddings=self.max_seq_len,
                attention_dropout=self.dropout,
            ),
            moe=MoEConfig(
                hidden_size=self.hidden_size,
                intermediate_size=max(4, int(self.hidden_size * self.mlp_ratio)),
                num_experts=8,
                num_shared_experts=1,
                num_experts_per_tok=2,
            ),
            enable_mcts=False,
            enable_code_interpreter=False,
        )
        return EmbodiedConfig(
            v2=v2,
            obs_dim=self.obs_dim,
            action_type_dim=self.action_dim,
            action_arg_vocab=self.action_arg_vocab,
            action_arg_length=self.action_arg_length,
            memory_slots=self.memory_slots,
            env_latent_dim=self.hidden_size,
            dropout=self.dropout,
            uncertainty_samples=4 if self.use_uncertainty else 1,
        )


def load_config() -> ServeConfig:
    risk_mode = os.getenv("VAGI_RISK_MODE", "standard").strip().lower()
    if risk_mode not in {"safe", "standard", "research"}:
        risk_mode = "standard"
    return ServeConfig(
        model_id=os.getenv("VAGI_MODEL_ID", "vagi"),
        device=os.getenv("VAGI_DEVICE", "cpu"),
        vocab_size=int(os.getenv("VAGI_VOCAB_SIZE", "256")),
        hidden_size=int(os.getenv("VAGI_HIDDEN_SIZE", "128")),
        n_layers=int(os.getenv("VAGI_LAYERS", "2")),
        n_heads=int(os.getenv("VAGI_HEADS", "4")),
        n_kv_heads=int(os.getenv("VAGI_KV_HEADS", "4")),
        mlp_ratio=float(os.getenv("VAGI_MLP_RATIO", "4.0")),
        max_seq_len=int(os.getenv("VAGI_MAX_SEQ_LEN", "256")),
        obs_dim=int(os.getenv("VAGI_OBS_DIM", "16")),
        obs_tokens=int(os.getenv("VAGI_OBS_TOKENS", "2")),
        action_dim=int(os.getenv("VAGI_ACTION_DIM", "8")),
        memory_slots=int(os.getenv("VAGI_MEMORY_SLOTS", "4")),
        dropout=float(os.getenv("VAGI_DROPOUT", "0.1")),
        use_world_pred=os.getenv("VAGI_USE_WORLD", "0") == "1",
        world_model_horizon=int(os.getenv("VAGI_WORLD_HORIZON", "1")),
        use_uncertainty=os.getenv("VAGI_USE_UNCERTAINTY", "0") == "1",
        action_arg_vocab=int(os.getenv("VAGI_ACTION_ARG_VOCAB", "256")),
        action_arg_length=int(os.getenv("VAGI_ACTION_ARG_LENGTH", "64")),
        risk_mode=risk_mode,
        max_consecutive_env_errors=int(os.getenv("VAGI_MAX_CONSECUTIVE_ENV_ERRORS", "3")),
        audit_max_records=int(os.getenv("VAGI_AUDIT_MAX_RECORDS", "5000")),
    )
