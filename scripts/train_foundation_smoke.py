#!/usr/bin/env python3
"""Short smoke loop for vAGI foundation continued pretraining."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.foundation_pipeline import load_simple_yaml
from scripts.train_foundation import run_foundation_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke train vAGI foundation for 100-500 steps.")
    parser.add_argument("--config", default="configs/train/foundation_v1.yaml")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-path", default="checkpoints/foundation_v1_smoke.pt")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_simple_yaml(Path(args.config)) if Path(args.config).exists() else {}
    settings.update(
        {
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seq_len": int(args.seq_len),
            "device": str(args.device),
            "save_path": str(args.save_path),
            "seed": int(args.seed),
            "resume": None,
        }
    )
    summary = run_foundation_training(settings)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
