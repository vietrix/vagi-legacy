#!/usr/bin/env python3
"""Train digital multimodal adapter for vAGI foundation core."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from core.foundation import FoundationMultimodalAdapter, MultimodalConfig
from scripts.foundation_pipeline import load_simple_yaml, resolve_device, seed_all


def _build_multimodal_config(settings: dict[str, Any]) -> MultimodalConfig:
    return MultimodalConfig(
        hidden_size=int(settings.get("hidden_size", 256)),
        image_size=int(settings.get("image_size", 224)),
        image_channels=int(settings.get("image_channels", 3)),
        patch_size=int(settings.get("patch_size", 16)),
        document_vocab_size=int(settings.get("document_vocab_size", 4096)),
        document_max_length=int(settings.get("document_max_length", 128)),
        fusion_dropout=float(settings.get("fusion_dropout", 0.1)),
    )


def run_multimodal_adapter_train(settings: dict[str, Any]) -> dict[str, Any]:
    seed = int(settings.get("seed", 7))
    seed_all(seed)
    device = resolve_device(settings.get("device"))
    model_id = str(settings.get("model_id", "vAGI-foundation-v1"))

    mm_cfg = _build_multimodal_config(settings)
    adapter = FoundationMultimodalAdapter(mm_cfg).to(device)
    adapter.train()

    steps = int(settings.get("steps", 300))
    batch_size = int(settings.get("batch_size", 4))
    lr = float(settings.get("learning_rate", 3e-4))
    weight_decay = float(settings.get("weight_decay", 0.01))
    log_every = int(settings.get("log_every", 25))
    save_path = Path(str(settings.get("save_path", "checkpoints/multimodal_adapter_v1.pt")))

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # Fixed teacher projection for deterministic synthetic supervision.
    teacher_proj = torch.randn((2, mm_cfg.hidden_size), device=device, dtype=torch.float32)

    losses: list[float] = []
    start_ts = time.perf_counter()
    for step in range(1, steps + 1):
        images = torch.randn(
            (batch_size, mm_cfg.image_channels, mm_cfg.image_size, mm_cfg.image_size),
            device=device,
            dtype=torch.float32,
        )
        doc_ids = torch.randint(
            low=0,
            high=mm_cfg.document_vocab_size,
            size=(batch_size, mm_cfg.document_max_length),
            device=device,
            dtype=torch.long,
        )

        outputs = adapter(images, doc_ids)

        img_signal = images.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        doc_signal = doc_ids.float().mean(dim=1, keepdim=True) / float(mm_cfg.document_vocab_size)
        teacher_features = torch.cat([img_signal, doc_signal], dim=-1)  # [B, 2]
        targets = torch.tanh(teacher_features @ teacher_proj)

        loss = loss_fn(outputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        value = float(loss.detach().cpu().item())
        losses.append(value)
        if step % max(1, log_every) == 0 or step == steps:
            print(json.dumps({"stage": "multimodal_adapter", "step": step, "loss": round(value, 6)}, ensure_ascii=False))

    elapsed = max(1e-6, time.perf_counter() - start_ts)
    summary = {
        "stage": "multimodal_adapter",
        "model_id": model_id,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "final_loss": losses[-1] if losses else None,
        "mean_loss": (sum(losses) / len(losses)) if losses else None,
        "elapsed_seconds": elapsed,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": "1.0.0",
        "model_family": "vAGI",
        "model_id": model_id,
        "training_stage": "multimodal_adapter",
        "multimodal_config": asdict(mm_cfg),
        "model_state_dict": adapter.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": steps,
        "summary": summary,
    }
    torch.save(payload, save_path)
    summary_path = save_path.with_suffix(".train_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved multimodal adapter checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train vAGI digital multimodal adapter.")
    parser.add_argument("--config", default="configs/train/multimodal_v1.yaml")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--image-channels", type=int, default=None)
    parser.add_argument("--document-vocab-size", type=int, default=None)
    parser.add_argument("--document-max-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-path", default="checkpoints/multimodal_adapter_v1.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_simple_yaml(args.config) if Path(args.config).exists() else {}
    for key in (
        "model_id",
        "seed",
        "device",
        "steps",
        "batch_size",
        "hidden_size",
        "image_size",
        "image_channels",
        "document_vocab_size",
        "document_max_length",
        "learning_rate",
        "weight_decay",
        "log_every",
        "save_path",
    ):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    run_multimodal_adapter_train(settings)


if __name__ == "__main__":
    main()
