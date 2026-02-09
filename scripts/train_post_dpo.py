#!/usr/bin/env python3
"""Direct Preference Optimization stage for vAGI foundation post-training."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from core.foundation import (
    FoundationCheckpointMeta,
    FoundationConfig,
    FoundationModel,
    save_foundation_checkpoint,
)
from scripts.foundation_pipeline import (
    build_foundation_config,
    cycle_records,
    encode_text,
    load_simple_yaml,
    pad_batch,
    read_jsonl,
    resolve_device,
    seed_all,
    sha256_file,
    text_from_record,
)


def _load_policy_model(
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


def _preference_from_record(record: dict[str, Any]) -> tuple[str, str, str]:
    prompt = text_from_record(record, prefer_keys=("prompt", "input", "question", "instruction"))
    chosen = text_from_record(record, prefer_keys=("chosen", "accepted", "response", "output", "answer"))
    rejected = text_from_record(record, prefer_keys=("rejected", "negative", "other"))
    if not prompt:
        prompt = "Explain the reasoning clearly."
    if not chosen:
        chosen = "I need more context to answer reliably."
    if not rejected:
        rejected = "I do not know."
    return prompt, chosen, rejected


def _build_preference_batch(
    records: list[dict[str, Any]],
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    selected = cycle_records(records, step=step, batch_size=batch_size)

    chosen_inputs: list[list[int]] = []
    rejected_inputs: list[list[int]] = []
    chosen_labels: list[list[int]] = []
    rejected_labels: list[list[int]] = []

    for rec in selected:
        prompt, chosen, rejected = _preference_from_record(rec)
        prompt_ids = encode_text(prompt, vocab_size=vocab_size, max_len=max(8, seq_len // 2))
        chosen_ids = encode_text(chosen, vocab_size=vocab_size, max_len=max(1, seq_len - len(prompt_ids)))
        rejected_ids = encode_text(rejected, vocab_size=vocab_size, max_len=max(1, seq_len - len(prompt_ids)))

        chosen_full = (prompt_ids + chosen_ids)[:seq_len]
        rejected_full = (prompt_ids + rejected_ids)[:seq_len]

        chosen_label = [-100] * min(len(prompt_ids), len(chosen_full))
        chosen_label.extend(chosen_full[len(chosen_label) :])
        rejected_label = [-100] * min(len(prompt_ids), len(rejected_full))
        rejected_label.extend(rejected_full[len(rejected_label) :])

        if len(chosen_full) < seq_len:
            chosen_full.extend([0] * (seq_len - len(chosen_full)))
            chosen_label.extend([-100] * (seq_len - len(chosen_label)))
        if len(rejected_full) < seq_len:
            rejected_full.extend([0] * (seq_len - len(rejected_full)))
            rejected_label.extend([-100] * (seq_len - len(rejected_label)))

        chosen_inputs.append(chosen_full)
        rejected_inputs.append(rejected_full)
        chosen_labels.append(chosen_label[:seq_len])
        rejected_labels.append(rejected_label[:seq_len])

    return {
        "chosen_input_ids": pad_batch(chosen_inputs, pad_id=0, device=device),
        "rejected_input_ids": pad_batch(rejected_inputs, pad_id=0, device=device),
        "chosen_labels": pad_batch(chosen_labels, pad_id=-100, device=device),
        "rejected_labels": pad_batch(rejected_labels, pad_id=-100, device=device),
    }


def _sequence_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    gather_labels = shift_labels.masked_fill(~valid, 0)
    token_log_probs = F.log_softmax(shift_logits, dim=-1).gather(-1, gather_labels.unsqueeze(-1)).squeeze(-1)
    token_log_probs = token_log_probs * valid.to(token_log_probs.dtype)
    return token_log_probs.sum(dim=-1)


def run_post_dpo(settings: dict[str, Any]) -> dict[str, Any]:
    seed = int(settings.get("seed", 7))
    seed_all(seed)
    device = resolve_device(settings.get("device"))

    policy, cfg = _load_policy_model(model_path=settings.get("model"), settings=settings, device=device)
    reference = copy.deepcopy(policy).to(device)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad = False
    policy.train()

    data_path = settings.get("data")
    records: list[dict[str, Any]] = []
    if data_path and Path(str(data_path)).exists():
        records = read_jsonl(data_path)
    if not records:
        records = [
            {
                "prompt": "What is 2 + 2?",
                "chosen": "2 + 2 = 4.",
                "rejected": "2 + 2 = 5.",
            }
        ]

    steps = int(settings.get("steps", 200))
    batch_size = int(settings.get("batch_size", 4))
    seq_len = int(settings.get("seq_len", 128))
    lr = float(settings.get("learning_rate", 5e-6))
    weight_decay = float(settings.get("weight_decay", 0.01))
    grad_clip_norm = float(settings.get("grad_clip_norm", 1.0))
    beta = float(settings.get("beta", 0.1))
    log_every = int(settings.get("log_every", 20))
    save_path = Path(str(settings.get("save_path", "checkpoints/post_dpo_v1.pt")))

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    margins: list[float] = []

    start_ts = time.perf_counter()
    for step in range(1, steps + 1):
        batch = _build_preference_batch(
            records,
            step=step - 1,
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=cfg.v2.vocab_size,
            device=device,
        )

        chosen_out = policy.forward_text(input_ids=batch["chosen_input_ids"], use_cache=False)
        rejected_out = policy.forward_text(input_ids=batch["rejected_input_ids"], use_cache=False)
        policy_chosen = _sequence_logprob(chosen_out["logits"], batch["chosen_labels"])
        policy_rejected = _sequence_logprob(rejected_out["logits"], batch["rejected_labels"])

        with torch.no_grad():
            ref_chosen_out = reference.forward_text(input_ids=batch["chosen_input_ids"], use_cache=False)
            ref_rejected_out = reference.forward_text(input_ids=batch["rejected_input_ids"], use_cache=False)
            ref_chosen = _sequence_logprob(ref_chosen_out["logits"], batch["chosen_labels"])
            ref_rejected = _sequence_logprob(ref_rejected_out["logits"], batch["rejected_labels"])

        logits = beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected))
        loss = -F.logsigmoid(logits).mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        margin_value = float((policy_chosen - policy_rejected).mean().detach().cpu().item())
        losses.append(loss_value)
        margins.append(margin_value)
        if step % max(1, log_every) == 0 or step == steps:
            print(
                json.dumps(
                    {
                        "stage": "post_dpo",
                        "step": step,
                        "loss": round(loss_value, 6),
                        "margin": round(margin_value, 6),
                    },
                    ensure_ascii=False,
                )
            )

    elapsed = max(1e-6, time.perf_counter() - start_ts)
    summary = {
        "stage": "post_dpo",
        "model_id": cfg.model_id,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "beta": beta,
        "final_loss": losses[-1] if losses else None,
        "mean_loss": (sum(losses) / len(losses)) if losses else None,
        "final_margin": margins[-1] if margins else None,
        "elapsed_seconds": elapsed,
    }

    meta = FoundationCheckpointMeta(
        checkpoint_version="1.0.0",
        model_family=cfg.model_family,
        model_id=cfg.model_id,
        training_stage="post_dpo",
        tokenizer_sha=sha256_file(settings.get("tokenizer_path")),
        data_manifest_sha=sha256_file(settings.get("data_manifest_path", "data/manifests/sources.yaml")),
        eval_manifest_sha=sha256_file(settings.get("eval_manifest_path", "configs/eval/proto_agi_v1.yaml")),
        seed=seed,
        notes={
            "base_model": str(settings.get("model") or ""),
            "beta": beta,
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
    print(f"Saved post-DPO checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-training DPO for vAGI foundation.")
    parser.add_argument("--config", default="configs/train/foundation_v1.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-path", default="checkpoints/post_dpo_v1.pt")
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
            "beta": args.beta,
            "log_every": args.log_every,
            "device": args.device,
            "seed": args.seed,
            "save_path": args.save_path,
            "tokenizer_path": args.tokenizer_path,
            "data_manifest_path": args.data_manifest_path,
            "eval_manifest_path": args.eval_manifest_path,
        }
    )
    run_post_dpo(settings)


if __name__ == "__main__":
    main()
