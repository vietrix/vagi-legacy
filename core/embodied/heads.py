"""Output heads for embodied world-model control."""

from __future__ import annotations

import torch
from torch import nn


class EmbodiedHeads(nn.Module):
    """Multi-task heads used by `EmbodiedModel`."""

    def __init__(
        self,
        hidden_size: int,
        action_type_dim: int,
        action_arg_vocab: int,
        action_arg_length: int,
        obs_dim: int,
    ) -> None:
        super().__init__()
        self.action_arg_vocab = action_arg_vocab
        self.action_arg_length = action_arg_length

        self.action_type = nn.Linear(hidden_size, action_type_dim)
        self.action_args = nn.Linear(hidden_size, action_arg_length * action_arg_vocab)

        self.value = nn.Linear(hidden_size, 1)
        self.next_obs = nn.Linear(hidden_size, obs_dim)
        self.reward = nn.Linear(hidden_size, 1)
        self.done = nn.Linear(hidden_size, 1)

        self.aleatoric_logvar = nn.Linear(hidden_size, 1)

    def forward(self, fused: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz = fused.shape[0]
        arg_logits = self.action_args(fused).view(
            bsz,
            self.action_arg_length,
            self.action_arg_vocab,
        )
        return {
            "action_type_logits": self.action_type(fused),
            "action_arg_logits": arg_logits,
            "value": self.value(fused),
            "next_obs_pred": self.next_obs(fused),
            "reward_pred": self.reward(fused),
            "done_logit": self.done(fused),
            "aleatoric_logvar": self.aleatoric_logvar(fused),
        }

