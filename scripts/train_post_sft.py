#!/usr/bin/env python3
"""Supervised fine-tuning stage for vAGI foundation post-training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from core.foundation import (
    FoundationCheckpointMeta,
    FoundationConfig,
    FoundationModel,
    FoundationPostTrainBatch,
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


def _load_model_for_sft(
    *,
    model_path: str | None,
    settings: dict[str, Any],
    device: torch.device,
) -> tuple[FoundationModel, FoundationConfig]:
    if model_path and Path(model_path).exists():
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        config_payload = payload.get("config")
        if isinstance(config_payload, dict):
            cfg = FoundationConfig.from_dict(config_payload)
        else:
            cfg = build_foundation_config(settings)
        model = FoundationModel(cfg).to(device)
        state_dict = payload.get("model_state_dict")
        if isinstance(state_dict, dict):
            model.load_state_dict(state_dict, strict=False)
        return model, cfg
    cfg = build_foundation_config(settings)
    return FoundationModel(cfg).to(device), cfg


def _extract_prompt_response(record: dict[str, Any]) -> tuple[str, str]:
    prompt = text_from_record(record, prefer_keys=("prompt", "input", "question", "instruction"))
    response = text_from_record(record, prefer_keys=("response", "output", "answer", "completion"))
    if not prompt and "messages" in record and isinstance(record["messages"], list):
        turns = []
        for item in record["messages"]:
            if isinstance(item, dict):
                role = str(item.get("role", "user"))
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    turns.append(f"{role}: {content.strip()}")
        if turns:
            text = "\n".join(turns)
            return text, text
    if not prompt and not response:
        raw = json.dumps(record, ensure_ascii=False)
        return raw, raw
    if not response:
        response = prompt
    return prompt, response


def _build_sft_batch(
    records: list[dict[str, Any]],
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    selected = cycle_records(records, step=step, batch_size=batch_size)
    seqs: list[list[int]] = []
    for record in selected:
        prompt, response = _extract_prompt_response(record)
        combined = f"User: {prompt}\nAssistant: {response}"
        ids = encode_text(combined, vocab_size=vocab_size, max_len=seq_len)
        if len(ids) < seq_len:
            ids.extend([0] * (seq_len - len(ids)))
        else:
            ids = ids[:seq_len]
        seqs.append(ids)
    return pad_batch(seqs, pad_id=0, device=device)


def run_post_sft(settings: dict[str, Any]) -> dict[str, Any]:
    seed = int(settings.get("seed", 7))
    seed_all(seed)
    device = resolve_device(settings.get("device"))

    model, cfg = _load_model_for_sft(
        model_path=settings.get("model"),
        settings=settings,
        device=device,
    )
    model.train()

    steps = int(settings.get("steps", 300))
    batch_size = int(settings.get("batch_size", 4))
    seq_len = int(settings.get("seq_len", 128))
    lr = float(settings.get("learning_rate", 1e-4))
    weight_decay = float(settings.get("weight_decay", 0.01))
    grad_clip_norm = float(settings.get("grad_clip_norm", 1.0))
    log_every = int(settings.get("log_every", 25))
    save_path = Path(str(settings.get("save_path", "checkpoints/post_sft_v1.pt")))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    records: list[dict[str, Any]] = []
    data_path = settings.get("data")
    if data_path and Path(str(data_path)).exists():
        records = read_jsonl(data_path)

    losses: list[float] = []
    start_ts = time.perf_counter()
    for step in range(1, steps + 1):
        if records:
            input_ids = _build_sft_batch(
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
        outputs = model.forward_posttrain(FoundationPostTrainBatch(input_ids=input_ids, labels=labels))
        loss = outputs["loss"]
        if loss is None:
            raise RuntimeError("SFT loss is unexpectedly None")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        value = float(loss.detach().cpu().item())
        losses.append(value)
        if step % max(1, log_every) == 0 or step == steps:
            print(json.dumps({"stage": "post_sft", "step": step, "loss": round(value, 6)}, ensure_ascii=False))

    elapsed = max(1e-6, time.perf_counter() - start_ts)
    summary = {
        "stage": "post_sft",
        "model_id": cfg.model_id,
        "seed": seed,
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
        training_stage="post_sft",
        tokenizer_sha=sha256_file(settings.get("tokenizer_path")),
        data_manifest_sha=sha256_file(settings.get("data_manifest_path", "data/manifests/sources.yaml")),
        eval_manifest_sha=sha256_file(settings.get("eval_manifest_path", "configs/eval/proto_agi_v1.yaml")),
        seed=seed,
        notes={
            "base_model": str(settings.get("model") or ""),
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
    print(f"Saved post-SFT checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-training SFT for vAGI foundation.")
    parser.add_argument("--config", default="configs/train/foundation_v1.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="checkpoints/post_sft_v1.pt")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--data-manifest-path", default="data/manifests/sources.yaml")
    parser.add_argument("--eval-manifest-path", default="configs/eval/proto_agi_v1.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_simple_yaml(args.config) if Path(args.config).exists() else {}
    settings.update(
        {
            "model": args.model,
            "data": args.data,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip_norm": args.grad_clip_norm,
            "log_every": args.log_every,
            "device": args.device,
            "seed": args.seed,
            "save_path": args.save_path,
            "tokenizer_path": args.tokenizer_path,
            "data_manifest_path": args.data_manifest_path,
            "eval_manifest_path": args.eval_manifest_path,
        }
    )
    run_post_sft(settings)


if __name__ == "__main__":
    main()
