#!/usr/bin/env python3
"""Offline multi-task pretraining smoke loop for Embodied v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from core.embodied import EmbodiedConfig, EmbodiedModel, EmbodiedTrainer, make_synthetic_transition_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EmbodiedModel with synthetic mixed-task batches.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save", type=str, default="checkpoints/embodied_offline.pt")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    cfg = EmbodiedConfig()
    model = EmbodiedModel(cfg)
    trainer = EmbodiedTrainer(
        model,
        lr=args.lr,
        device=args.device,
        use_bf16=args.bf16,
        max_grad_norm=1.0,
    )

    logs = []
    for step in range(1, args.steps + 1):
        batch = make_synthetic_transition_batch(
            cfg,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            device=trainer.device,
        )
        stats = trainer.train_step(batch)
        logs.append(stats)
        if step % max(1, args.log_every) == 0:
            print(
                json.dumps(
                    {
                        "step": stats["step"],
                        "loss": round(stats["loss"], 6),
                        "grad_norm": round(stats["grad_norm"], 6),
                    }
                )
            )

    save_path = Path(args.save)
    trainer.save_checkpoint(
        save_path,
        extra_state={
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
        },
    )
    summary_path = save_path.with_suffix(".train_summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "final_step": trainer.global_step,
                "final_loss": logs[-1]["loss"] if logs else None,
                "save_path": str(save_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint: {save_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
