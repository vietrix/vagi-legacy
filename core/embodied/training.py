"""Training helpers for Embodied v2 offline pretraining."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Optional

import torch

from .config import EmbodiedConfig
from .model import EmbodiedModel
from .types import ActionBatch, TransitionBatch


def make_synthetic_transition_batch(
    cfg: EmbodiedConfig,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device | str,
) -> TransitionBatch:
    """Build a dense multi-task synthetic batch for smoke training."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")

    input_ids = torch.randint(0, cfg.v2.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
    action_type = torch.randint(0, cfg.action_type_dim, (batch_size,), dtype=torch.long, device=device)
    action_args = torch.randint(
        0,
        cfg.action_arg_vocab,
        (batch_size, cfg.action_arg_length),
        dtype=torch.long,
        device=device,
    )
    targets = {
        "action_type": action_type.clone(),
        "action_args": action_args.clone(),
        "value": torch.randn(batch_size, 1, device=device),
        "next_obs": torch.randn(batch_size, cfg.obs_dim, device=device),
        "reward": torch.randn(batch_size, 1, device=device),
        "done": torch.randint(0, 2, (batch_size, 1), dtype=torch.float32, device=device),
    }
    return TransitionBatch(
        input_ids=input_ids,
        attention_mask=None,
        labels=input_ids.clone(),
        obs=torch.randn(batch_size, cfg.obs_dim, device=device),
        prev_action=action_type.clone(),
        action_mask=torch.ones(batch_size, cfg.action_type_dim, dtype=torch.float32, device=device),
        actions=ActionBatch(action_type=action_type, action_args=action_args),
        targets=targets,
    )


class EmbodiedTrainer:
    """Minimal trainer for embodied offline pretraining."""

    def __init__(
        self,
        model: EmbodiedModel,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        lr: float = 3e-4,
        weight_decay: float = 0.0,
        device: torch.device | str = "cpu",
        use_bf16: bool = False,
        max_grad_norm: float = 1.0,
        stable_eval_mode: bool = True,
    ) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.optimizer = optimizer or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.use_bf16 = bool(use_bf16)
        self.max_grad_norm = float(max_grad_norm)
        self.stable_eval_mode = bool(stable_eval_mode)
        self.global_step = 0

    def _to_device(self, batch: TransitionBatch | dict[str, Any]) -> TransitionBatch:
        if isinstance(batch, dict):
            batch = TransitionBatch.from_dict(batch)
        if not isinstance(batch, TransitionBatch):
            raise TypeError("batch must be TransitionBatch or dict")

        def _move(value: Any) -> Any:
            if torch.is_tensor(value):
                return value.to(self.device)
            if isinstance(value, dict):
                return {k: _move(v) for k, v in value.items()}
            return value

        moved_actions = None
        if batch.actions is not None:
            moved_actions = ActionBatch(
                action_type=batch.actions.action_type.to(self.device),
                action_args=None if batch.actions.action_args is None else batch.actions.action_args.to(self.device),
                action_mask=None if batch.actions.action_mask is None else batch.actions.action_mask.to(self.device),
            )

        return TransitionBatch(
            input_ids=batch.input_ids.to(self.device),
            attention_mask=None if batch.attention_mask is None else batch.attention_mask.to(self.device),
            obs=None if batch.obs is None else batch.obs.to(self.device),
            prev_action=None if batch.prev_action is None else batch.prev_action.to(self.device),
            state=None if batch.state is None else batch.state.to(self.device),
            labels=None if batch.labels is None else batch.labels.to(self.device),
            actions=moved_actions,
            targets=None if batch.targets is None else _move(batch.targets),
            action_mask=None if batch.action_mask is None else batch.action_mask.to(self.device),
        )

    def train_step(self, batch: TransitionBatch | dict[str, Any]) -> dict[str, Any]:
        if self.stable_eval_mode:
            # Keep gradients enabled but avoid unstable train-time branches in backbone.
            self.model.eval()
        else:
            self.model.train()
        prepared = self._to_device(batch)
        self.optimizer.zero_grad(set_to_none=True)

        use_amp = self.use_bf16 and self.device.type in {"cpu", "cuda"}
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            outputs = self.model.forward(prepared)
            loss = outputs.get("loss")
            if loss is None:
                raise RuntimeError("Missing loss in embodied train step")

        loss_finite = bool(torch.isfinite(loss).item())
        if not loss_finite:
            raise RuntimeError("Non-finite loss detected")

        loss.backward()
        grad_norm = 0.0
        if self.max_grad_norm > 0:
            clipped = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            grad_norm = float(clipped.item()) if torch.is_tensor(clipped) else float(clipped)
        self.optimizer.step()
        self.global_step += 1

        breakdown = {
            name: float(value.detach().cpu().item())
            for name, value in outputs.get("losses_breakdown", {}).items()
        }
        return {
            "step": self.global_step,
            "loss": float(loss.detach().cpu().item()),
            "loss_finite": loss_finite,
            "grad_norm": grad_norm,
            "losses_breakdown": breakdown,
        }

    def train_steps(
        self,
        batches: Iterable[TransitionBatch | dict[str, Any]],
        *,
        max_steps: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        logs: list[dict[str, Any]] = []
        for batch in batches:
            logs.append(self.train_step(batch))
            if max_steps is not None and len(logs) >= max_steps:
                break
        return logs

    def save_checkpoint(self, path: str | Path, extra_state: Optional[dict[str, Any]] = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": int(self.global_step),
            "config": self.model.cfg,
            "config_dict": asdict(self.model.cfg),
            "extra_state": extra_state or {},
        }
        torch.save(payload, out_path)

    def load_checkpoint(self, path: str | Path, strict: bool = True) -> dict[str, Any]:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"], strict=strict)
        opt_state = payload.get("optimizer_state_dict")
        if opt_state is not None:
            self.optimizer.load_state_dict(opt_state)
        self.global_step = int(payload.get("global_step", 0))
        return payload
