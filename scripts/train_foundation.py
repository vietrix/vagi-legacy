#!/usr/bin/env python3
"""Continued pretraining entrypoint for vAGI foundation core."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from core.foundation import (
    FoundationCheckpointMeta,
    FoundationModel,
    FoundationPretrainBatch,
    load_foundation_checkpoint,
    save_foundation_checkpoint,
)
from scripts.foundation_pipeline import (
    build_foundation_config,
    cycle_records,
    encode_text,
    load_simple_yaml,
    pad_batch,
    random_lm_batch,
    read_jsonl,
    resolve_device,
    seed_all,
    sha256_file,
    text_from_record,
)


def _collect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in (
        "model_id",
        "model_family",
        "dense_first",
        "enable_multimodal",
        "max_text_length",
        "seed",
        "device",
        "steps",
        "batch_size",
        "seq_len",
        "learning_rate",
        "weight_decay",
        "grad_clip_norm",
        "log_every",
        "save_path",
        "resume",
        "data",
        "tokenizer_path",
        "data_manifest_path",
        "eval_manifest_path",
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return overrides


def _load_train_text_batch(
    records: list[dict[str, Any]],
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    picked = cycle_records(records, step=step, batch_size=batch_size)
    sequences: list[list[int]] = []
    for record in picked:
        text = text_from_record(
            record,
            prefer_keys=("text", "content", "prompt", "input", "output", "answer"),
        )
        if not text:
            text = json.dumps(record, ensure_ascii=False)
        ids = encode_text(text, vocab_size=vocab_size, max_len=seq_len)
        if len(ids) < seq_len:
            ids.extend([0] * (seq_len - len(ids)))
        else:
            ids = ids[:seq_len]
        sequences.append(ids)
    return pad_batch(sequences, pad_id=0, device=device)


def run_foundation_training(settings: dict[str, Any]) -> dict[str, Any]:
    seed = int(settings.get("seed", 7))
    seed_all(seed)

    device = resolve_device(settings.get("device"))
    cfg = build_foundation_config(settings)
    model = FoundationModel(cfg).to(device)
    model.train()

    steps = int(settings.get("steps", 500))
    batch_size = int(settings.get("batch_size", 4))
    seq_len = int(settings.get("seq_len", 128))
    lr = float(settings.get("learning_rate", 3e-4))
    weight_decay = float(settings.get("weight_decay", 0.01))
    grad_clip_norm = float(settings.get("grad_clip_norm", 1.0))
    log_every = int(settings.get("log_every", 50))
    data_path = settings.get("data")
    save_path = Path(str(settings.get("save_path", "checkpoints/foundation_v1.pt")))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start_step = 0
    resume_path = settings.get("resume")
    if resume_path:
        payload = load_foundation_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            map_location=device,
            strict=False,
        )
        start_step = int(payload.get("step", 0))

    records: list[dict[str, Any]] = []
    if data_path:
        path = Path(str(data_path))
        if path.exists():
            records = read_jsonl(path)

    losses: list[float] = []
    start_ts = time.perf_counter()

    for step in range(start_step + 1, steps + 1):
        if records:
            input_ids = _load_train_text_batch(
                records,
                step=step - 1,
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=cfg.v2.vocab_size,
                device=device,
            )
        else:
            input_ids = random_lm_batch(
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=cfg.v2.vocab_size,
                device=device,
            )
        labels = input_ids.clone()
        batch = FoundationPretrainBatch(input_ids=input_ids, labels=labels)
        outputs = model.forward_pretrain(batch)
        loss = outputs["loss"]
        if loss is None:
            raise RuntimeError("pretrain loss is unexpectedly None")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        losses.append(loss_value)
        if step % max(1, log_every) == 0 or step == steps:
            print(
                json.dumps(
                    {
                        "stage": "pretrain",
                        "step": step,
                        "loss": round(loss_value, 6),
                    },
                    ensure_ascii=False,
                )
            )

    elapsed = max(1e-6, time.perf_counter() - start_ts)
    summary = {
        "stage": "pretrain",
        "model_id": cfg.model_id,
        "seed": seed,
        "device": str(device),
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "final_loss": losses[-1] if losses else None,
        "mean_loss": (sum(losses) / len(losses)) if losses else None,
        "tokens_per_second": float((steps * batch_size * seq_len) / elapsed),
        "elapsed_seconds": elapsed,
    }

    meta = FoundationCheckpointMeta(
        checkpoint_version="1.0.0",
        model_family=cfg.model_family,
        model_id=cfg.model_id,
        training_stage="pretrain",
        tokenizer_sha=sha256_file(settings.get("tokenizer_path")),
        data_manifest_sha=sha256_file(settings.get("data_manifest_path", "data/manifests/sources.yaml")),
        eval_manifest_sha=sha256_file(settings.get("eval_manifest_path", "configs/eval/proto_agi_v1.yaml")),
        seed=seed,
        notes={
            "batch_size": batch_size,
            "seq_len": seq_len,
            "learning_rate": lr,
            "weight_decay": weight_decay,
        },
    )
    save_foundation_checkpoint(
        save_path,
        model=model,
        config_dict=cfg.to_dict(),
        meta=meta,
        optimizer=optimizer,
        step=steps,
        extra_state=summary,
    )

    summary_path = save_path.with_suffix(".train_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved foundation checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train vAGI foundation model (continued pretraining).")
    parser.add_argument("--config", default="configs/train/foundation_v1.yaml")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--model-family", default=None)
    parser.add_argument("--dense-first", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--enable-multimodal", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--max-text-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-path", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--data-manifest-path", default=None)
    parser.add_argument("--eval-manifest-path", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings: dict[str, Any] = {}
    config_path = Path(args.config)
    if config_path.exists():
        settings.update(load_simple_yaml(config_path))
    settings.update(_collect_overrides(args))
    run_foundation_training(settings)


if __name__ == "__main__":
    main()
