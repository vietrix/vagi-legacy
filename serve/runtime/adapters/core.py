"""Model adapter for vAGI serving (Embodied v2 primary path)."""

from __future__ import annotations

from typing import Any, Optional

import torch

try:
    from vagi_core import EmbodiedConfig, EmbodiedModel, EmbodiedState
except ModuleNotFoundError:
    from core.embodied import EmbodiedConfig, EmbodiedModel, EmbodiedState


class CoreAdapter:
    def __init__(self, cfg: EmbodiedConfig, device: str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = EmbodiedModel(cfg).to(self.device)
        self.model.eval()

    def init_state(self, batch_size: int) -> EmbodiedState:
        return self.model.init_state(batch_size=batch_size, device=self.device, cache_max_len=None)

    def step(
        self,
        *,
        input_ids: torch.Tensor,
        obs: Optional[torch.Tensor],
        state: EmbodiedState,
        task_ids: Optional[torch.Tensor] = None,
        prev_action: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        _ = task_ids
        if obs is None:
            raise ValueError("obs is required for embodied step")
        obs = obs.to(device=self.device, dtype=torch.float32)
        state = state.to(self.device)
        if prev_action is None:
            prev_action = input_ids[:, -1]
        prev_action = prev_action.to(device=self.device, dtype=torch.long)
        if action_mask is not None:
            action_mask = action_mask.to(device=self.device, dtype=torch.float32)
        return self.model.step_env(
            obs=obs,
            prev_action=prev_action,
            state=state,
            action_mask=action_mask,
        )

    def plan(
        self,
        *,
        input_ids: torch.Tensor,
        obs: Optional[torch.Tensor],
        state: EmbodiedState,
        task_ids: Optional[torch.Tensor],
        num_candidates: int,
        horizon: int,
        uncertainty_weight: float,
        info_gain_weight: float,
        strategy: str,
        action_mask: Optional[torch.Tensor] = None,
        random_seed: Optional[int] = None,
        **kwargs: Any,
    ) -> dict:
        _ = (task_ids, input_ids, info_gain_weight, kwargs)
        if obs is None:
            raise ValueError("obs is required for embodied planning")
        planner_cfg = {
            "strategy": strategy,
            "horizon": int(horizon),
            "num_candidates": int(num_candidates),
            "uncertainty_weight": float(uncertainty_weight),
            "value_spread_weight": float(kwargs.pop("risk_penalty", 0.5) or 0.5),
            "random_seed": random_seed,
        }
        if action_mask is not None:
            planner_cfg["action_mask"] = action_mask.to(device=self.device, dtype=torch.float32)
        return self.model.plan(
            obs=obs.to(device=self.device, dtype=torch.float32),
            state=state.to(self.device),
            planner_cfg=planner_cfg,
        )
