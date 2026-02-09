"""Configuration for the vAGI embodied/world-model core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from ..architecture.config import MLAConfig, MoEConfig, VAGIv2Config


def _default_v2_config() -> VAGIv2Config:
    """Small, test-friendly v2 backbone config."""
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
class PlannerConfig:
    """Planner knobs for online embodied control."""

    strategy: Literal["cem", "tree"] = "cem"
    horizon: int = 3
    num_candidates: int = 8
    cem_iters: int = 3
    elite_frac: float = 0.25
    tree_branching: int = 3
    uncertainty_weight: float = 1.0
    value_spread_weight: float = 0.5
    random_seed: Optional[int] = None
    max_horizon: Optional[int] = None
    max_candidates: Optional[int] = None
    min_confidence_to_act: float = 0.0
    action_validity_threshold: float = 0.0
    ood_uncertainty_threshold: Optional[float] = None
    ood_policy: Literal["policy_only", "stop"] = "policy_only"


@dataclass
class TrainingConfig:
    """Loss weights for offline multi-task pretraining."""

    lm_weight: float = 1.0
    policy_weight: float = 1.0
    value_weight: float = 0.5
    world_weight: float = 1.0
    reward_weight: float = 0.5
    done_weight: float = 0.5
    action_arg_weight: float = 0.5


@dataclass
class EmbodiedConfig:
    """Top-level config for `EmbodiedModel`."""

    foundation_model_id: str = "vAGI-foundation-v1"
    dense_first: bool = True
    v2: VAGIv2Config = field(default_factory=_default_v2_config)

    obs_dim: int = 64
    action_type_dim: int = 9
    action_arg_vocab: int = 256
    action_arg_length: int = 64

    memory_slots: int = 8
    env_latent_dim: int = 0  # 0 => use hidden_size

    dropout: float = 0.1
    uncertainty_samples: int = 4

    planner: PlannerConfig = field(default_factory=PlannerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    codeenv_action_types: tuple[str, ...] = (
        "RUN_TESTS",
        "READ_FILE",
        "LIST_DIR",
        "SEARCH",
        "APPLY_PATCH",
        "PLAN_READ_ERRORS",
        "PLAN_LOCATE_SOURCE",
        "PLAN_PATCH",
        "PLAN_VERIFY",
    )
    codeenv_default_paths: tuple[str, ...] = (
        "src/buggy.py",
        "tests/test_buggy.py",
        ".",
    )

    def __post_init__(self) -> None:
        if not self.foundation_model_id:
            raise ValueError("foundation_model_id must be non-empty")
        if self.obs_dim <= 0:
            raise ValueError("obs_dim must be > 0")
        if self.action_type_dim <= 0:
            raise ValueError("action_type_dim must be > 0")
        if self.action_arg_vocab <= 1:
            raise ValueError("action_arg_vocab must be > 1")
        if self.action_arg_length <= 0:
            raise ValueError("action_arg_length must be > 0")
        if self.memory_slots <= 0:
            raise ValueError("memory_slots must be > 0")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if self.uncertainty_samples <= 0:
            raise ValueError("uncertainty_samples must be > 0")

        if self.env_latent_dim <= 0:
            self.env_latent_dim = self.v2.hidden_size

        if self.planner.horizon <= 0:
            raise ValueError("planner.horizon must be > 0")
        if self.planner.num_candidates <= 0:
            raise ValueError("planner.num_candidates must be > 0")
        if self.planner.cem_iters <= 0:
            raise ValueError("planner.cem_iters must be > 0")
        if not (0.0 < self.planner.elite_frac <= 1.0):
            raise ValueError("planner.elite_frac must be in (0, 1]")
        if self.planner.max_horizon is not None and self.planner.max_horizon <= 0:
            raise ValueError("planner.max_horizon must be > 0")
        if self.planner.max_candidates is not None and self.planner.max_candidates <= 0:
            raise ValueError("planner.max_candidates must be > 0")
        if not (0.0 <= self.planner.min_confidence_to_act <= 1.0):
            raise ValueError("planner.min_confidence_to_act must be in [0, 1]")
        if not (0.0 <= self.planner.action_validity_threshold <= 1.0):
            raise ValueError("planner.action_validity_threshold must be in [0, 1]")

