"""Multimodal adapters for vAGI foundation core (digital scope)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class MultimodalConfig:
    hidden_size: int = 256
    image_size: int = 224
    image_channels: int = 3
    patch_size: int = 16
    document_vocab_size: int = 4096
    document_max_length: int = 512
    fusion_dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if self.image_size <= 0:
            raise ValueError("image_size must be > 0")
        if self.image_channels <= 0:
            raise ValueError("image_channels must be > 0")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be > 0")
        if self.document_vocab_size <= 1:
            raise ValueError("document_vocab_size must be > 1")
        if self.document_max_length <= 0:
            raise ValueError("document_max_length must be > 0")
        if not (0.0 <= self.fusion_dropout < 1.0):
            raise ValueError("fusion_dropout must be in [0, 1)")


class FoundationMultimodalAdapter(nn.Module):
    """Simple multimodal projector used by foundation post-training stages."""

    def __init__(self, cfg: MultimodalConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.image_encoder = nn.Sequential(
            nn.Conv2d(cfg.image_channels, cfg.hidden_size // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(cfg.hidden_size // 2, cfg.hidden_size, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.document_embed = nn.Embedding(cfg.document_vocab_size, cfg.hidden_size)
        self.document_norm = nn.LayerNorm(cfg.hidden_size)
        self.fusion = nn.Sequential(
            nn.Linear(cfg.hidden_size * 2, cfg.hidden_size),
            nn.GELU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.LayerNorm(cfg.hidden_size),
        )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("image must have shape (B, C, H, W)")
        feat = self.image_encoder(image)
        return feat.flatten(start_dim=1)

    def encode_document(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (B, T)")
        token_ids = token_ids[:, : self.cfg.document_max_length]
        emb = self.document_embed(token_ids)
        pooled = emb.mean(dim=1)
        return self.document_norm(pooled)

    def forward(self, image: torch.Tensor, document_token_ids: torch.Tensor) -> torch.Tensor:
        image_feat = self.encode_image(image)
        doc_feat = self.encode_document(document_token_ids)
        return self.fusion(torch.cat([image_feat, doc_feat], dim=-1))
