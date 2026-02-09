#!/usr/bin/env python3
"""Local-first GRPO-style post-training loop for vAGI foundation."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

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


def _load_policy(
    *,
    model_path: str | None,
    settings: dict[str, Any],
    device: torch.device,
) -> tuple[FoundationModel, FoundationConfig]:
    if model_path and Path(model_path).exists():
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg_payload = payload.get("config")
        cfg = FoundationConfig.from_dict(cfg_payload) if isinstance(cfg_payload, dict) else build_foundation_config(settings)
        model = FoundationModel(cfg).to(device)
        state = payload.get("model_state_dict")
        if isinstance(state, dict):
            model.load_state_dict(state, strict=False)
        return model, cfg
    cfg = build_foundation_config(settings)
    return FoundationModel(cfg).to(device), cfg


def _infer_reward(record: dict[str, Any]) -> float:
    value = record.get("reward")
    if isinstance(value, (int, float)):
        return float(value)
    answer = text_from_record(record, prefer_keys=("completion", "response", "output", "answer"))
    if not answer:
        answer = json.dumps(record, ensure_ascii=False)
    # Heuristic: prefer concise but non-trivial outputs.
    length = len(answer.strip())
    if length == 0:
        return -1.0
    return float(max(-1.0, min(1.0, math.log1p(length) / 6.0)))


def _build_grpo_batch(
    records: list[dict[str, Any]],
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = cycle_records(records, step=step, batch_size=batch_size)
    seqs: list[list[int]] = []
    rewards: list[float] = []
    for rec in selected:
        prompt = text_from_record(rec, prefer_keys=("prompt", "input", "question", "instruction"))
        completion = text_from_record(rec, prefer_keys=("completion", "response", "output", "answer"))
        if not prompt and not completion:
            prompt = "Provide a step-by-step solution."
            completion = json.dumps(rec, ensure_ascii=False)
        full = f"{prompt}\n{completion}".strip()
        ids = encode_text(full, vocab_size=vocab_size, max_len=seq_len)
        if len(ids) < seq_len:
            ids.extend([0] * (seq_len - len(ids)))
        else:
            ids = ids[:seq_len]
        seqs.append(ids)
        rewards.append(_infer_reward(rec))
    return (
        pad_batch(seqs, pad_id=0, device=device),
        torch.tensor(rewards, dtype=torch.float32, device=device),
    )


def _masked_sequence_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != 0
    token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape[0], shift_labels.shape[1])
    token_loss = token_loss * valid.to(token_loss.dtype)
    denom = valid.sum(dim=-1).clamp(min=1).to(token_loss.dtype)
    return token_loss.sum(dim=-1) / denom


def run_post_grpo(settings: dict[str, Any]) -> dict[str, Any]:
    seed = int(settings.get("seed", 7))
    seed_all(seed)
    device = resolve_device(settings.get("device"))

    model_path = settings.get("model") or settings.get("model_name")
    policy, cfg = _load_policy(model_path=model_path, settings=settings, device=device)
    reference = copy.deepcopy(policy).to(device).eval()
    for p in reference.parameters():
        p.requires_grad = False
    policy.train()

    records: list[dict[str, Any]] = []
    data_path = settings.get("dataset_name") or settings.get("data")
    if data_path and Path(str(data_path)).exists():
        records = read_jsonl(data_path)
    if not records:
        records = [{"prompt": "Say hello", "completion": "Hello from vAGI.", "reward": 0.5}]

    steps = int(settings.get("steps", 200))
    batch_size = int(settings.get("batch_size", 4))
    seq_len = int(settings.get("seq_len", 128))
    lr = float(settings.get("learning_rate", 1e-5))
    weight_decay = float(settings.get("weight_decay", 0.01))
    grad_clip_norm = float(settings.get("grad_clip_norm", 1.0))
    kl_coef = float(settings.get("kl_coef", 0.05))
    log_every = int(settings.get("log_every", 20))
    save_path = Path(str(settings.get("save_path", "checkpoints/post_grpo_v1.pt")))

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    mean_rewards: list[float] = []

    start_ts = time.perf_counter()
    for step in range(1, steps + 1):
        if records:
            input_ids, rewards = _build_grpo_batch(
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
            rewards = torch.zeros(batch_size, dtype=torch.float32, device=device)

        labels = input_ids.clone()
        out = policy.forward_posttrain(
            FoundationPostTrainBatch(
                input_ids=input_ids,
                labels=labels,
                rewards=rewards.unsqueeze(-1),
            )
        )
        logits = out["logits"]
        seq_ce = _masked_sequence_ce(logits, labels)

        reward_adv = rewards - rewards.mean()
        reward_adv = reward_adv / reward_adv.std(unbiased=False).clamp_min(1e-6)
        weights = torch.exp(-reward_adv).clamp(0.25, 4.0)
        policy_loss = (seq_ce * weights).mean()

        with torch.no_grad():
            ref_logits = reference.forward_text(input_ids=input_ids, use_cache=False)["logits"]
        kl = F.kl_div(
            F.log_softmax(logits, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        )
        loss = policy_loss + kl_coef * kl

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        reward_value = float(rewards.mean().detach().cpu().item())
        losses.append(loss_value)
        mean_rewards.append(reward_value)
        if step % max(1, log_every) == 0 or step == steps:
            print(
                json.dumps(
                    {
                        "stage": "post_grpo",
                        "step": step,
                        "loss": round(loss_value, 6),
                        "mean_reward": round(reward_value, 6),
                    },
                    ensure_ascii=False,
                )
            )

    elapsed = max(1e-6, time.perf_counter() - start_ts)
    summary = {
        "stage": "post_grpo",
        "model_id": cfg.model_id,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "kl_coef": kl_coef,
        "final_loss": losses[-1] if losses else None,
        "mean_loss": (sum(losses) / len(losses)) if losses else None,
        "mean_reward": (sum(mean_rewards) / len(mean_rewards)) if mean_rewards else None,
        "elapsed_seconds": elapsed,
    }

    meta = FoundationCheckpointMeta(
        checkpoint_version="1.0.0",
        model_family=cfg.model_family,
        model_id=cfg.model_id,
        training_stage="post_grpo",
        tokenizer_sha=sha256_file(settings.get("tokenizer_path")),
        data_manifest_sha=sha256_file(settings.get("data_manifest_path", "data/manifests/sources.yaml")),
        eval_manifest_sha=sha256_file(settings.get("eval_manifest_path", "configs/eval/proto_agi_v1.yaml")),
        seed=seed,
        notes={
            "base_model": str(model_path or ""),
            "kl_coef": kl_coef,
            "learning_rate": lr,
        },
    )
    save_foundation_checkpoint(
        save_path,
        model=policy,
        config_dict=cfg.to_dict(),
        meta=meta,
        optimizer=optimizer,
        step=steps,
        extra_state=summary,
    )
    summary_path = save_path.with_suffix(".train_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved post-GRPO checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GRPO-style post-training for vAGI foundation.")
    parser.add_argument("--config", default="configs/train/foundation_v1.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--dataset_name", default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="checkpoints/post_grpo_v1.pt")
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
            "model_name": args.model_name,
            "data": args.data,
            "dataset_name": args.dataset_name,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "grad_clip_norm": args.grad_clip_norm,
            "kl_coef": args.kl_coef,
            "log_every": args.log_every,
            "device": args.device,
            "seed": args.seed,
            "save_path": args.save_path,
            "tokenizer_path": args.tokenizer_path,
            "data_manifest_path": args.data_manifest_path,
            "eval_manifest_path": args.eval_manifest_path,
        }
    )
    run_post_grpo(settings)


if __name__ == "__main__":
    main()
