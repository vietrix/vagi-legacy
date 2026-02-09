"""Embodied world-model core built on the vAGI v2 (MLA+MoE) backbone."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Optional

import torch
from torch import nn
from torch.nn import functional as F

from ..foundation import FoundationConfig, FoundationModel
from .config import EmbodiedConfig, PlannerConfig
from .dsl import ConstrainedActionDecoder
from .heads import EmbodiedHeads
from .state import EmbodiedState
from .types import ActionBatch, TransitionBatch


class EmbodiedModel(nn.Module):
    """Unified embodied model API for offline + online control."""

    def __init__(self, cfg: EmbodiedConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.foundation_cfg = FoundationConfig.from_v2(
            cfg.v2,
            model_id=cfg.foundation_model_id,
            model_family="vAGI",
            dense_first=cfg.dense_first,
            enable_multimodal=False,
        )
        self.foundation = FoundationModel(self.foundation_cfg)
        # Backward-compat alias for existing embodied internals/tests.
        self.backbone = self.foundation.backbone
        self.lm_head = self.foundation.lm_head

        hidden_size = cfg.v2.hidden_size
        self.obs_encoder = nn.Sequential(
            nn.Linear(cfg.obs_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.prev_action_embed = nn.Embedding(cfg.action_type_dim, hidden_size)

        self.memory_reader = nn.Linear(hidden_size, hidden_size, bias=False)
        self.memory_writer = nn.Linear(hidden_size, hidden_size)
        self.memory_gate = nn.Linear(hidden_size * 2, hidden_size)

        self.env_to_hidden = nn.Linear(cfg.env_latent_dim, hidden_size)
        self.env_latent_update = nn.Linear(hidden_size * 2, cfg.env_latent_dim)

        self.fusion_norm = nn.LayerNorm(hidden_size)
        self.fusion_dropout = nn.Dropout(cfg.dropout)

        self.heads = EmbodiedHeads(
            hidden_size=hidden_size,
            action_type_dim=cfg.action_type_dim,
            action_arg_vocab=cfg.action_arg_vocab,
            action_arg_length=cfg.action_arg_length,
            obs_dim=cfg.obs_dim,
        )
        self.action_decoder = ConstrainedActionDecoder(
            action_types=cfg.codeenv_action_types,
            default_paths=cfg.codeenv_default_paths,
        )

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device | str] = None,
        cache_max_len: Optional[int] = None,
    ) -> EmbodiedState:
        """Initialize embodied recurrent state."""
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        model_device = next(self.parameters()).device
        model_dtype = next(self.parameters()).dtype
        device = device or model_device
        _ = cache_max_len  # Reserved for future cache-size policy.
        return EmbodiedState(
            past_key_values=None,
            memory_slots=torch.zeros(
                (batch_size, self.cfg.memory_slots, self.cfg.v2.hidden_size),
                device=device,
                dtype=model_dtype,
            ),
            timestep=0,
            env_latent=torch.zeros(
                (batch_size, self.cfg.env_latent_dim),
                device=device,
                dtype=model_dtype,
            ),
        )

    def _ensure_state(
        self,
        state: Optional[EmbodiedState],
        *,
        batch_size: int,
        device: torch.device,
    ) -> EmbodiedState:
        if state is None:
            return self.init_state(batch_size=batch_size, device=device)
        if state.memory_slots.shape[0] != batch_size:
            raise ValueError("state batch size mismatch")
        return state.to(device)

    def _normalize_prev_action(
        self,
        prev_action: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if prev_action is None:
            return torch.zeros(batch_size, dtype=torch.long, device=device)
        if prev_action.ndim == 2:
            prev_action = prev_action[:, -1]
        if prev_action.ndim != 1:
            raise ValueError("prev_action must have shape (B,) or (B, 1)")
        if prev_action.shape[0] != batch_size:
            raise ValueError("prev_action batch mismatch")
        return prev_action.to(device=device, dtype=torch.long)

    def _fuse_hidden(
        self,
        hidden_last: torch.Tensor,
        obs: Optional[torch.Tensor],
        prev_action: Optional[torch.Tensor],
        state: EmbodiedState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = hidden_last.shape[0]
        device = hidden_last.device
        dtype = hidden_last.dtype

        if obs is None:
            obs_feat = torch.zeros((bsz, self.cfg.v2.hidden_size), device=device, dtype=dtype)
        else:
            obs_feat = self.obs_encoder(obs.to(dtype=dtype))

        prev_ids = self._normalize_prev_action(prev_action, batch_size=bsz, device=device)
        prev_ids = prev_ids.remainder(self.cfg.action_type_dim)
        prev_feat = self.prev_action_embed(prev_ids)

        mem_read = state.memory_slots.mean(dim=1)
        mem_feat = self.memory_reader(mem_read)
        env_feat = self.env_to_hidden(state.env_latent.to(dtype=dtype))

        fused = hidden_last + obs_feat + prev_feat + mem_feat + env_feat
        fused = self.fusion_norm(fused)
        if self.training:
            fused = self.fusion_dropout(fused)
        return fused, obs_feat

    def _update_state(
        self,
        state: EmbodiedState,
        fused: torch.Tensor,
        obs_feat: torch.Tensor,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]],
        *,
        timestep_delta: int = 1,
    ) -> EmbodiedState:
        mem = state.memory_slots
        slot_scores = torch.einsum("bmd,bd->bm", mem, fused)
        slot_weights = torch.softmax(slot_scores, dim=-1).unsqueeze(-1)
        write_value = self.memory_writer(fused).unsqueeze(1)
        candidate = mem + slot_weights * write_value

        mem_read = mem.mean(dim=1)
        gate = torch.sigmoid(self.memory_gate(torch.cat([fused, mem_read], dim=-1))).unsqueeze(1)
        mem_next = (1.0 - gate) * mem + gate * candidate

        env_next = torch.tanh(self.env_latent_update(torch.cat([fused, obs_feat], dim=-1)))
        return EmbodiedState(
            past_key_values=past_key_values,
            memory_slots=mem_next,
            timestep=int(state.timestep + timestep_delta),
            env_latent=env_next,
        )

    @staticmethod
    def _apply_action_mask(
        logits: torch.Tensor,
        action_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if action_mask is None:
            return logits
        if action_mask.shape != logits.shape:
            raise ValueError("action_mask must match action_type_logits shape")
        mask_bool = action_mask > 0
        masked = logits.masked_fill(~mask_bool, -1e9)
        all_invalid = mask_bool.sum(dim=-1) == 0
        if all_invalid.any():
            masked = masked.clone()
            masked[all_invalid] = logits[all_invalid]
        return masked

    def _compute_uncertainty(
        self,
        fused: torch.Tensor,
        aleatoric_logvar: torch.Tensor,
    ) -> torch.Tensor:
        aleatoric = torch.exp(torch.clamp(aleatoric_logvar, min=-10.0, max=10.0))
        epistemic = torch.zeros_like(aleatoric)
        if self.training and self.cfg.uncertainty_samples > 1 and self.cfg.dropout > 0.0:
            samples = []
            for _ in range(self.cfg.uncertainty_samples):
                dropped = F.dropout(fused, p=self.cfg.dropout, training=True)
                samples.append(self.heads.value(dropped))
            epistemic = torch.stack(samples, dim=0).var(dim=0, unbiased=False)
        return aleatoric + epistemic

    def _decode_actions(
        self,
        action_type_logits: torch.Tensor,
        action_arg_logits: torch.Tensor,
        *,
        env_name: str,
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        action_ids = torch.argmax(action_type_logits, dim=-1)
        arg_ids = torch.argmax(action_arg_logits, dim=-1)
        actions = [
            self.action_decoder.decode(
                int(action_ids[idx].item()),
                arg_ids[idx].detach().cpu().tolist(),
                env_name=env_name,
            )
            for idx in range(action_ids.shape[0])
        ]
        valid = self.action_decoder.validate_batch(actions, device=action_type_logits.device)
        return actions, valid, action_ids

    def _compute_losses(
        self,
        outputs: dict[str, Any],
        batch: TransitionBatch,
    ) -> tuple[Optional[torch.Tensor], dict[str, torch.Tensor]]:
        losses: dict[str, torch.Tensor] = {}
        targets = batch.targets or {}

        if batch.labels is not None and batch.labels.shape[1] > 1:
            shift_logits = outputs["lm_logits"][:, :-1, :].contiguous()
            shift_labels = batch.labels[:, 1:].contiguous()
            losses["lm"] = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            )

        action_targets = None
        action_arg_targets = None
        if batch.actions is not None:
            if isinstance(batch.actions, ActionBatch):
                action_targets = batch.actions.action_type
                action_arg_targets = batch.actions.action_args
            else:
                raise TypeError("actions must be ActionBatch")

        if "action_type" in targets:
            action_targets = targets["action_type"]
        if action_targets is not None:
            losses["policy"] = F.cross_entropy(outputs["action_type_logits"], action_targets.long())

        if "action_args" in targets:
            action_arg_targets = targets["action_args"]
        if action_arg_targets is not None:
            logits = outputs["action_arg_logits"].reshape(-1, outputs["action_arg_logits"].shape[-1])
            labels = action_arg_targets.long().reshape(-1)
            losses["action_args"] = F.cross_entropy(logits, labels)

        if "value" in targets:
            losses["value"] = F.mse_loss(outputs["value"], targets["value"])
        if "next_obs" in targets:
            losses["world"] = F.mse_loss(outputs["next_obs_pred"], targets["next_obs"])
        if "reward" in targets:
            losses["reward"] = F.mse_loss(outputs["reward_pred"], targets["reward"])
        if "done" in targets:
            losses["done"] = F.binary_cross_entropy_with_logits(outputs["done_logit"], targets["done"])

        if not losses:
            return None, {}

        w = self.cfg.training
        weights = {
            "lm": w.lm_weight,
            "policy": w.policy_weight,
            "value": w.value_weight,
            "world": w.world_weight,
            "reward": w.reward_weight,
            "done": w.done_weight,
            "action_args": w.action_arg_weight,
        }
        total = torch.zeros((), device=next(iter(losses.values())).device)
        for name, loss in losses.items():
            total = total + weights.get(name, 1.0) * loss
        return total, losses

    def forward(self, batch: TransitionBatch | dict[str, Any]) -> dict[str, Any]:
        """Offline training forward pass."""
        if isinstance(batch, dict):
            batch = TransitionBatch.from_dict(batch)
        if not isinstance(batch, TransitionBatch):
            raise TypeError("batch must be TransitionBatch or dict")

        batch.validate(obs_dim=self.cfg.obs_dim)
        bsz = batch.input_ids.shape[0]
        device = batch.input_ids.device
        state = self._ensure_state(batch.state, batch_size=bsz, device=device)

        backbone_out = self.backbone(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            past_key_values=state.past_key_values,
            use_cache=True,
        )
        hidden_seq = backbone_out["last_hidden_state"]
        lm_logits = self.lm_head(hidden_seq)
        hidden_last = hidden_seq[:, -1, :]

        fused, obs_feat = self._fuse_hidden(hidden_last, batch.obs, batch.prev_action, state)
        heads = self.heads(fused)
        heads["action_type_logits"] = self._apply_action_mask(heads["action_type_logits"], batch.action_mask)
        uncertainty = self._compute_uncertainty(fused, heads["aleatoric_logvar"])
        state_out = self._update_state(
            state,
            fused,
            obs_feat,
            backbone_out["past_key_values"],
            timestep_delta=batch.input_ids.shape[1],
        )

        action_texts, action_valid, action_ids = self._decode_actions(
            heads["action_type_logits"],
            heads["action_arg_logits"],
            env_name="codeenv",
        )

        outputs: dict[str, Any] = {
            "lm_logits": lm_logits,
            "action_type_logits": heads["action_type_logits"],
            "action_arg_logits": heads["action_arg_logits"],
            "value": heads["value"],
            "next_obs_pred": heads["next_obs_pred"],
            "reward_pred": heads["reward_pred"],
            "done_logit": heads["done_logit"],
            "uncertainty": uncertainty,
            "state": state_out,
            "action_type": action_ids,
            "action_text": action_texts,
            "action_valid": action_valid,
            "moe_aux_loss": backbone_out.get("moe_aux_loss"),
        }
        total, losses = self._compute_losses(outputs, batch)
        outputs["loss"] = total
        outputs["losses_breakdown"] = losses
        return outputs

    @torch.no_grad()
    def step_env(
        self,
        obs: torch.Tensor,
        prev_action: torch.Tensor | int,
        state: EmbodiedState,
        action_mask: Optional[torch.Tensor] = None,
        *,
        env_name: str = "codeenv",
    ) -> dict[str, Any]:
        """Single online interaction step."""
        if obs.ndim != 2 or obs.shape[1] != self.cfg.obs_dim:
            raise ValueError("obs must have shape (B, obs_dim)")
        batch_size = obs.shape[0]
        device = obs.device
        state = self._ensure_state(state, batch_size=batch_size, device=device)

        if isinstance(prev_action, int):
            prev_action = torch.full((batch_size,), int(prev_action), dtype=torch.long, device=device)
        prev_ids = self._normalize_prev_action(prev_action, batch_size=batch_size, device=device)
        token_ids = prev_ids.remainder(self.cfg.v2.vocab_size).unsqueeze(-1)

        backbone_out = self.backbone(
            input_ids=token_ids,
            attention_mask=None,
            past_key_values=state.past_key_values,
            use_cache=True,
        )
        hidden_seq = backbone_out["last_hidden_state"]
        lm_logits = self.lm_head(hidden_seq)
        hidden_last = hidden_seq[:, -1, :]

        fused, obs_feat = self._fuse_hidden(hidden_last, obs, prev_ids, state)
        heads = self.heads(fused)
        heads["action_type_logits"] = self._apply_action_mask(heads["action_type_logits"], action_mask)
        uncertainty = self._compute_uncertainty(fused, heads["aleatoric_logvar"])

        state_out = self._update_state(state, fused, obs_feat, backbone_out["past_key_values"], timestep_delta=1)
        action_texts, action_valid, action_ids = self._decode_actions(
            heads["action_type_logits"],
            heads["action_arg_logits"],
            env_name=env_name,
        )
        return {
            "lm_logits": lm_logits,
            "action_type_logits": heads["action_type_logits"],
            "action_arg_logits": heads["action_arg_logits"],
            "value": heads["value"],
            "next_obs_pred": heads["next_obs_pred"],
            "reward_pred": heads["reward_pred"],
            "done_logit": heads["done_logit"],
            "uncertainty": uncertainty,
            "state": state_out,
            "action_type": action_ids,
            "action_text": action_texts,
            "action_valid": action_valid,
        }

    @torch.no_grad()
    def prefill_text(
        self,
        input_ids: torch.Tensor,
        state: Optional[EmbodiedState] = None,
    ) -> dict[str, Any]:
        """Prefill cache from a text prefix for stateful decode."""
        if input_ids.dtype != torch.long or input_ids.ndim != 2:
            raise TypeError("input_ids must be torch.long with shape (B, T)")
        batch_size = input_ids.shape[0]
        device = input_ids.device
        state = self._ensure_state(state, batch_size=batch_size, device=device)
        backbone_out = self.backbone(
            input_ids=input_ids,
            past_key_values=state.past_key_values,
            use_cache=True,
        )
        hidden_seq = backbone_out["last_hidden_state"]
        lm_logits = self.lm_head(hidden_seq)
        hidden_last = hidden_seq[:, -1, :]
        obs_zero = torch.zeros((batch_size, self.cfg.obs_dim), device=device, dtype=hidden_last.dtype)
        prev_ids = input_ids[:, -1].remainder(self.cfg.action_type_dim)
        fused, obs_feat = self._fuse_hidden(hidden_last, obs_zero, prev_ids, state)
        state_out = self._update_state(
            state,
            fused,
            obs_feat,
            backbone_out["past_key_values"],
            timestep_delta=input_ids.shape[1],
        )
        return {"lm_logits": lm_logits, "state": state_out}

    @torch.no_grad()
    def step_text(
        self,
        input_ids: torch.Tensor,
        state: EmbodiedState,
    ) -> dict[str, Any]:
        """Single-token decode step using cached state."""
        if input_ids.dtype != torch.long or input_ids.ndim != 2:
            raise TypeError("input_ids must be torch.long with shape (B, T)")
        if input_ids.shape[1] <= 0:
            raise ValueError("input_ids must include at least one token")
        batch_size = input_ids.shape[0]
        device = input_ids.device
        state = self._ensure_state(state, batch_size=batch_size, device=device)

        backbone_out = self.backbone(
            input_ids=input_ids,
            past_key_values=state.past_key_values,
            use_cache=True,
        )
        hidden_seq = backbone_out["last_hidden_state"]
        lm_logits = self.lm_head(hidden_seq)
        hidden_last = hidden_seq[:, -1, :]
        obs_zero = torch.zeros((batch_size, self.cfg.obs_dim), device=device, dtype=hidden_last.dtype)
        prev_ids = input_ids[:, -1].remainder(self.cfg.action_type_dim)
        fused, obs_feat = self._fuse_hidden(hidden_last, obs_zero, prev_ids, state)
        state_out = self._update_state(state, fused, obs_feat, backbone_out["past_key_values"], timestep_delta=1)
        return {"lm_logits": lm_logits, "state": state_out}

    def _sample_from_probs(self, probs: torch.Tensor, num_samples: int) -> torch.Tensor:
        probs = probs.clamp_min(0.0)
        denom = probs.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(probs, 1.0 / probs.shape[-1])
        safe = torch.where(denom > 0.0, probs / denom.clamp_min(1e-8), uniform)
        return torch.multinomial(safe, num_samples=num_samples, replacement=True)

    def _evaluate_sequences(
        self,
        obs: torch.Tensor,
        state: EmbodiedState,
        sequences: torch.Tensor,
        *,
        action_mask: Optional[torch.Tensor],
        uncertainty_weight: float,
        value_spread_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, num_candidates, horizon = sequences.shape
        obs_roll = obs.repeat_interleave(num_candidates, dim=0)
        state_roll = state.repeat_interleave(num_candidates)
        value_sum = torch.zeros((batch_size * num_candidates,), device=obs.device, dtype=obs.dtype)
        uncertainty_sum = torch.zeros_like(value_sum)

        for depth in range(horizon):
            actions = sequences[:, :, depth].reshape(-1)
            step_out = self.step_env(
                obs_roll,
                actions,
                state_roll,
                action_mask=action_mask.repeat_interleave(num_candidates, dim=0) if action_mask is not None else None,
            )
            value_sum = value_sum + step_out["value"].squeeze(-1)
            uncertainty_sum = uncertainty_sum + step_out["uncertainty"].squeeze(-1)
            obs_roll = step_out["next_obs_pred"]
            state_roll = step_out["state"]

        mean_value = (value_sum / float(horizon)).view(batch_size, num_candidates)
        mean_uncertainty = (uncertainty_sum / float(horizon)).view(batch_size, num_candidates)
        scores = mean_value - float(uncertainty_weight) * mean_uncertainty
        if value_spread_weight > 0.0:
            spread = scores.std(dim=-1, keepdim=True)
            scores = scores - float(value_spread_weight) * spread
        return scores, mean_value, mean_uncertainty

    def _build_budget(
        self,
        planner: PlannerConfig,
        *,
        confidence: torch.Tensor,
        root_uncertainty: torch.Tensor,
        action_valid_ratio: torch.Tensor,
    ) -> tuple[dict[str, Any], bool, Optional[str]]:
        horizon = int(planner.horizon)
        num_candidates = int(planner.num_candidates)
        mode = "normal"
        early_stop = False
        stop_reason = None

        if planner.max_horizon is not None:
            horizon = min(horizon, int(planner.max_horizon))
        if planner.max_candidates is not None:
            num_candidates = min(num_candidates, int(planner.max_candidates))

        conf_min = float(confidence.min().item())
        uncertainty_max = float(root_uncertainty.max().item())
        validity_min = float(action_valid_ratio.min().item())

        if planner.min_confidence_to_act > 0.0 and conf_min < planner.min_confidence_to_act:
            mode = "low_confidence"
            horizon = 1
            num_candidates = max(1, min(num_candidates, 2))

        if planner.action_validity_threshold > 0.0 and validity_min < planner.action_validity_threshold:
            mode = "low_validity"
            horizon = 1
            num_candidates = 1

        if planner.ood_uncertainty_threshold is not None and uncertainty_max > planner.ood_uncertainty_threshold:
            mode = "ood"
            if planner.ood_policy == "stop":
                early_stop = True
                stop_reason = "ood_uncertainty"
                horizon = 1
                num_candidates = 1
            else:
                horizon = 1
                num_candidates = 1
                stop_reason = "policy_only_due_to_ood"

        budget = {
            "mode": mode,
            "horizon": int(max(1, horizon)),
            "num_candidates": int(max(1, num_candidates)),
            "confidence": confidence.detach(),
            "uncertainty": root_uncertainty.detach(),
        }
        return budget, early_stop, stop_reason

    @torch.no_grad()
    def plan(
        self,
        obs: torch.Tensor,
        state: EmbodiedState,
        planner_cfg: PlannerConfig | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Vectorized planning (`cem` or `tree`) with action validity masks."""
        if obs.ndim != 2 or obs.shape[1] != self.cfg.obs_dim:
            raise ValueError("obs must have shape (B, obs_dim)")
        batch_size = obs.shape[0]
        device = obs.device
        state = self._ensure_state(state, batch_size=batch_size, device=device)

        action_mask = None
        planner: PlannerConfig
        if planner_cfg is None:
            planner = self.cfg.planner
        elif isinstance(planner_cfg, PlannerConfig):
            planner = planner_cfg
        elif isinstance(planner_cfg, dict):
            planner_payload = dict(planner_cfg)
            action_mask = planner_payload.pop("action_mask", None)
            planner = PlannerConfig(**planner_payload)
        else:
            raise TypeError("planner_cfg must be PlannerConfig, dict, or None")

        if planner.random_seed is not None:
            torch.manual_seed(int(planner.random_seed))

        if action_mask is not None and not isinstance(action_mask, torch.Tensor):
            action_mask = torch.tensor(action_mask, dtype=torch.float32, device=device)
        if action_mask is not None:
            action_mask = action_mask.to(device=device, dtype=torch.float32)
            if action_mask.ndim == 1:
                action_mask = action_mask.unsqueeze(0).expand(batch_size, -1)

        root_out = self.step_env(
            obs=obs,
            prev_action=torch.zeros(batch_size, dtype=torch.long, device=device),
            state=state,
            action_mask=action_mask,
        )
        root_logits = root_out["action_type_logits"]
        action_dim = root_logits.shape[-1]
        root_probs = torch.softmax(root_logits, dim=-1)
        confidence = root_probs.max(dim=-1).values
        root_uncertainty = root_out["uncertainty"].squeeze(-1)
        if action_mask is None:
            action_valid_ratio = torch.ones(batch_size, device=device, dtype=root_probs.dtype)
        else:
            action_valid_ratio = (action_mask > 0).to(root_probs.dtype).mean(dim=-1)

        budget, early_stop, stop_reason = self._build_budget(
            planner,
            confidence=confidence,
            root_uncertainty=root_uncertainty,
            action_valid_ratio=action_valid_ratio,
        )
        horizon = int(budget["horizon"])
        num_candidates = int(budget["num_candidates"])

        if early_stop:
            fallback_action = torch.argmax(root_logits, dim=-1)
            return {
                "mode": "plan",
                "strategy": planner.strategy,
                "action": fallback_action,
                "action_type_logits": root_logits,
                "candidate_actions": fallback_action.view(batch_size, 1, 1),
                "candidate_values": confidence.view(batch_size, 1),
                "confidence": confidence.view(batch_size, 1),
                "uncertainty": root_uncertainty.view(batch_size, 1),
                "budget": budget,
                "stopReason": stop_reason,
                "early_stop": True,
                "planner_cfg": asdict(planner),
            }

        if planner.strategy == "tree":
            branch = min(int(planner.tree_branching), action_dim)
            topk = torch.topk(root_logits, k=branch, dim=-1)
            candidates = topk.indices
            sequences = candidates.unsqueeze(-1).expand(-1, -1, horizon).contiguous()
            scores, mean_values, mean_uncertainties = self._evaluate_sequences(
                obs,
                state,
                sequences,
                action_mask=action_mask,
                uncertainty_weight=planner.uncertainty_weight,
                value_spread_weight=planner.value_spread_weight,
            )
            best_idx = torch.argmax(scores, dim=-1)
            action = candidates.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)
            return {
                "mode": "plan",
                "strategy": "tree",
                "action": action,
                "action_type_logits": root_logits,
                "candidate_actions": sequences,
                "candidate_values": scores,
                "confidence": confidence.view(batch_size, 1),
                "uncertainty": mean_uncertainties.mean(dim=-1, keepdim=True),
                "budget": budget,
                "stopReason": stop_reason,
                "early_stop": False,
                "planner_cfg": asdict(planner),
            }

        elite_count = max(1, int(num_candidates * planner.elite_frac))

        probs = torch.softmax(root_logits, dim=-1)
        if action_mask is not None:
            probs = probs * (action_mask > 0).to(probs.dtype)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs_t = probs.unsqueeze(1).repeat(1, horizon, 1)

        sequences = torch.zeros(
            (batch_size, num_candidates, horizon),
            dtype=torch.long,
            device=device,
        )
        scores = torch.zeros((batch_size, num_candidates), dtype=obs.dtype, device=device)
        mean_values = torch.zeros_like(scores)
        mean_uncertainties = torch.zeros_like(scores)
        for _ in range(planner.cem_iters):
            sampled_steps = [
                self._sample_from_probs(probs_t[:, step, :], num_candidates)
                for step in range(horizon)
            ]
            sequences = torch.stack(sampled_steps, dim=-1)
            scores, mean_values, mean_uncertainties = self._evaluate_sequences(
                obs,
                state,
                sequences,
                action_mask=action_mask,
                uncertainty_weight=planner.uncertainty_weight,
                value_spread_weight=planner.value_spread_weight,
            )
            elite_idx = torch.topk(scores, k=elite_count, dim=-1).indices
            elite_seq = torch.gather(
                sequences,
                1,
                elite_idx.unsqueeze(-1).expand(-1, -1, horizon),
            )

            new_probs = torch.zeros_like(probs_t)
            for step in range(horizon):
                counts = torch.zeros((batch_size, action_dim), device=device, dtype=probs.dtype)
                step_actions = elite_seq[:, :, step]
                for row in range(batch_size):
                    counts[row].scatter_add_(
                        0,
                        step_actions[row],
                        torch.ones(step_actions.shape[1], dtype=probs.dtype, device=device),
                    )
                if action_mask is not None:
                    counts = counts * (action_mask > 0).to(counts.dtype)
                counts = counts + 1e-6
                counts = counts / counts.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                new_probs[:, step, :] = counts
            probs_t = new_probs

        best_idx = torch.argmax(scores, dim=-1)
        best_seq = torch.gather(
            sequences,
            1,
            best_idx.view(batch_size, 1, 1).expand(-1, 1, horizon),
        ).squeeze(1)
        action = best_seq[:, 0]
        return {
            "mode": "plan",
            "strategy": "cem",
            "action": action,
            "action_type_logits": root_logits,
            "candidate_actions": sequences,
            "candidate_values": scores,
            "confidence": confidence.view(batch_size, 1),
            "uncertainty": mean_uncertainties.mean(dim=-1, keepdim=True),
            "budget": budget,
            "stopReason": stop_reason,
            "early_stop": False,
            "planner_cfg": asdict(planner),
        }

