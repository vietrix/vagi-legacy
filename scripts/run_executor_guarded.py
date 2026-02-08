#!/usr/bin/env python3
"""Run AGIExecutor with configurable runtime guardrails."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from core.agi import AGIExecutor, AGIModel, load_agi_tiny_config
from envs.code_env.code_env import CodeEnv
from envs.toy_env import ToyEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run guarded AGIExecutor and export audit log.")
    parser.add_argument("--env", choices=["toy", "code"], default="toy")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--risk-mode", choices=["safe", "standard", "research"], default="standard")
    parser.add_argument("--max-action-retries", type=int, default=2)
    parser.add_argument("--max-consecutive-env-errors", type=int, default=3)
    parser.add_argument("--audit-out", type=str, default="runs/executor_audit.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_agi_tiny_config()
    model = AGIModel(cfg).eval()
    executor = AGIExecutor(
        model=model,
        max_steps=args.steps,
        max_action_retries=args.max_action_retries,
        risk_mode=args.risk_mode,
        max_consecutive_env_errors=args.max_consecutive_env_errors,
    )

    if args.env == "code":
        env = CodeEnv(obs_dim=cfg.obs_dim, max_steps=args.steps, max_run_tests=2, seed=0)
        initial_obs = env.reset().unsqueeze(0)
    else:
        env = ToyEnv(obs_dim=cfg.obs_dim, action_dim=cfg.action_dim, max_steps=args.steps, seed=0)
        initial_obs = env.reset().unsqueeze(0)

    history = executor.execute_episode(initial_obs=initial_obs, max_steps=args.steps, env=env)
    audit_path = Path(args.audit_out)
    executor.export_audit_json(audit_path)
    stats = executor.get_statistics()

    print(json.dumps({"steps": len(history), "stats": stats, "audit": str(audit_path)}, indent=2))


if __name__ == "__main__":
    main()
