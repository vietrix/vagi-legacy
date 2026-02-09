"""Canonical foundation model wrapper for vAGI."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
from torch import nn

from ..architecture.modeling_vagi import VAGIModel
from .config import FoundationConfig
from .interfaces import (
    AuthenticEvalBatch,
    FoundationEvalBatch,
    FoundationPostTrainBatch,
    FoundationPretrainBatch,
    FoundationState,
)
from ..training.calibration import brier_score, expected_calibration_error


class FoundationModel(nn.Module):
    """Unified text foundation core used by training/runtime entrypoints."""

    def __init__(self, cfg: FoundationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = VAGIModel(cfg.v2)
        self.lm_head = nn.Linear(cfg.v2.hidden_size, cfg.v2.vocab_size, bias=False)
        if cfg.v2.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embed_tokens.weight

    def init_state(self, batch_size: int, device: Optional[torch.device | str] = None) -> FoundationState:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        _ = device
        return FoundationState(past_key_values=None, timestep=0)

    def forward_backbone(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[FoundationState] = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")

        past_key_values = None if state is None else state.past_key_values
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden_states = outputs["last_hidden_state"]
        logits = self.lm_head(hidden_states)
        next_state = FoundationState(
            past_key_values=outputs["past_key_values"],
            timestep=(0 if state is None else int(state.timestep)) + int(input_ids.shape[1]),
        )
        return {
            "hidden_states": hidden_states,
            "logits": logits,
            "state": next_state,
            "moe_aux_loss": outputs.get("moe_aux_loss"),
            "attentions": outputs.get("attentions"),
        }

    def forward_text(
        self,
        *,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[FoundationState] = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        outputs = self.forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            state=state,
            use_cache=use_cache,
        )
        logits = outputs["logits"]
        loss = None
        if labels is not None:
            if labels.dtype != torch.long:
                raise TypeError("labels must be torch.long")
            if labels.shape != input_ids.shape:
                raise ValueError("labels must match input_ids shape")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_labels.view(-1),
            )
            moe_aux = outputs.get("moe_aux_loss")
            loss = ce_loss if moe_aux is None else ce_loss + moe_aux
        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": outputs["hidden_states"],
            "state": outputs["state"],
            "moe_aux_loss": outputs.get("moe_aux_loss"),
            "attentions": outputs.get("attentions"),
        }

    def forward_pretrain(self, batch: FoundationPretrainBatch | dict[str, Any]) -> dict[str, Any]:
        if isinstance(batch, dict):
            batch = FoundationPretrainBatch(**batch)
        if not isinstance(batch, FoundationPretrainBatch):
            raise TypeError("batch must be FoundationPretrainBatch or dict")
        batch.validate()
        return self.forward_text(
            input_ids=batch.input_ids,
            labels=batch.labels,
            attention_mask=batch.attention_mask,
            state=batch.state,
            use_cache=True,
        )

    def forward_posttrain(self, batch: FoundationPostTrainBatch | dict[str, Any]) -> dict[str, Any]:
        if isinstance(batch, dict):
            batch = FoundationPostTrainBatch(**batch)
        if not isinstance(batch, FoundationPostTrainBatch):
            raise TypeError("batch must be FoundationPostTrainBatch or dict")
        batch.validate()
        outputs = self.forward_text(
            input_ids=batch.input_ids,
            labels=batch.labels,
            attention_mask=batch.attention_mask,
            state=batch.state,
            use_cache=True,
        )
        if batch.rewards is not None:
            rewards = batch.rewards.view(batch.rewards.shape[0], -1).mean(dim=1)
            # Keep post-training reward signal explicit in output for trainer hooks.
            outputs["reward_mean"] = rewards.mean()
        return outputs

    @torch.no_grad()
    def forward_eval(self, batch: FoundationEvalBatch | dict[str, Any]) -> dict[str, Any]:
        if isinstance(batch, dict):
            batch = FoundationEvalBatch(**batch)
        if not isinstance(batch, FoundationEvalBatch):
            raise TypeError("batch must be FoundationEvalBatch or dict")
        batch.validate()
        outputs = self.forward_text(
            input_ids=batch.input_ids,
            labels=batch.labels,
            attention_mask=batch.attention_mask,
            state=None,
            use_cache=False,
        )
        metrics: dict[str, Any] = {}
        if outputs["loss"] is not None:
            loss_value = float(outputs["loss"].detach().cpu().item())
            metrics["loss"] = loss_value
            metrics["perplexity"] = float(math.exp(loss_value)) if loss_value < 20 else float("inf")
        return {"metrics": metrics, **outputs}

    @torch.no_grad()
    def forward_authentic_eval(self, batch: AuthenticEvalBatch | dict[str, Any]) -> dict[str, Any]:
        """Evaluate truthfulness/calibration-oriented contracts for Authentic Intelligence."""
        if isinstance(batch, dict):
            batch = AuthenticEvalBatch(**batch)
        if not isinstance(batch, AuthenticEvalBatch):
            raise TypeError("batch must be AuthenticEvalBatch or dict")
        batch.validate()

        outputs = self.forward_text(
            input_ids=batch.prompt_ids,
            labels=batch.reference_labels,
            attention_mask=None,
            state=None,
            use_cache=False,
        )
        logits = outputs["logits"]
        token_probs = torch.softmax(logits, dim=-1)
        max_conf = token_probs.max(dim=-1).values

        metrics: dict[str, Any] = {}
        if outputs["loss"] is not None:
            loss_value = float(outputs["loss"].detach().cpu().item())
            metrics["loss"] = loss_value
            metrics["perplexity"] = float(math.exp(loss_value)) if loss_value < 20 else float("inf")

        # Default factual mask: treat all tokens as factual for calibration summary.
        factual_mask = (
            torch.ones_like(max_conf, dtype=torch.bool)
            if batch.factual_mask is None
            else batch.factual_mask.to(dtype=torch.bool)
        )
        if factual_mask.any():
            selected_conf = max_conf[factual_mask]
            metrics["mean_confidence"] = float(selected_conf.mean().detach().cpu().item())
            metrics["mean_uncertainty"] = float((1.0 - selected_conf).mean().detach().cpu().item())
        else:
            metrics["mean_confidence"] = 0.0
            metrics["mean_uncertainty"] = 1.0

        if batch.confidence_targets is not None:
            target = batch.confidence_targets.reshape(-1).to(dtype=max_conf.dtype, device=max_conf.device)
            pred = max_conf.mean(dim=-1).reshape(-1)
            if target.shape[0] == pred.shape[0]:
                brier = brier_score(pred, target)
                ece, _ = expected_calibration_error(pred, target)
                metrics["brier"] = float(brier.detach().cpu().item())
                metrics["ece"] = float(ece.detach().cpu().item())

        return {"metrics": metrics, **outputs}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        do_sample: bool = True,
    ) -> torch.Tensor:
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must be torch.long")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (B, T)")
        if max_new_tokens <= 0:
            return input_ids

        generated = input_ids
        state = None
        for _ in range(max_new_tokens):
            step_ids = generated if state is None else generated[:, -1:]
            outputs = self.forward_text(input_ids=step_ids, state=state, use_cache=True)
            state = outputs["state"]
            logits = outputs["logits"][:, -1, :]
            if temperature != 1.0:
                logits = logits / max(temperature, 1e-5)

            if top_k > 0:
                k = min(int(top_k), logits.shape[-1])
                threshold = torch.topk(logits, k=k, dim=-1).values[..., -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            if do_sample:
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=-1)
        return generated
