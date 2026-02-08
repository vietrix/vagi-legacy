#!/usr/bin/env python3
"""
Freeze baseline metrics before major embodied migrations.

Outputs:
- artifacts/baseline/baseline_<timestamp>.json
- docs/eval_baseline.md
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from core.embodied import EmbodiedConfig, EmbodiedModel
from envs.code_env.code_env import CodeEnv
from envs.toy_env import ToyEnv


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _measure_serve_decode(seed: int, warmup_steps: int = 8, steps: int = 128) -> dict:
    _seed_all(seed)
    model = EmbodiedModel(EmbodiedConfig()).eval()
    device = torch.device("cpu")
    model.to(device)

    input_ids = torch.randint(0, model.cfg.v2.vocab_size, (1, 16), dtype=torch.long, device=device)
    prefill = model.prefill_text(input_ids)
    state = prefill["state"]
    token = input_ids[:, -1:].clone()

    for _ in range(warmup_steps):
        out = model.step_text(token, state)
        state = out["state"]
        token = torch.argmax(out["lm_logits"][:, -1, :], dim=-1, keepdim=True)

    start = time.perf_counter()
    for _ in range(steps):
        out = model.step_text(token, state)
        state = out["state"]
        token = torch.argmax(out["lm_logits"][:, -1, :], dim=-1, keepdim=True)
    elapsed = max(1e-6, time.perf_counter() - start)
    return {
        "decode_steps": int(steps),
        "elapsed_s": elapsed,
        "tokens_per_s": float(steps / elapsed),
    }


def _run_toyenv_random(seed: int, episodes: int = 10, steps: int = 24) -> dict:
    rewards = []
    for offset in range(episodes):
        env = ToyEnv(obs_dim=8, action_dim=4, max_steps=steps, seed=seed + offset)
        _ = env.reset()
        total_reward = 0.0
        for _ in range(steps):
            action = random.randint(0, env.action_dim - 1)
            _obs, reward, done, _info = env.step(action)
            total_reward += float(reward)
            if done:
                break
        rewards.append(total_reward)
    mean_reward = sum(rewards) / max(1, len(rewards))
    return {"episodes": episodes, "mean_reward": float(mean_reward), "rewards": rewards}


def _run_codeenv_random(seed: int, episodes: int = 5, steps: int = 8) -> dict:
    actions = [
        "PLAN_READ_ERRORS()",
        "PLAN_LOCATE_SOURCE()",
        "PLAN_PATCH()",
        "PLAN_VERIFY()",
        'READ_FILE("src/buggy.py")',
        'READ_FILE("tests/test_buggy.py")',
        'SEARCH("return")',
        "RUN_TESTS()",
    ]
    solved = 0
    validity_hits = 0
    total_actions = 0
    run_tests_invocations = 0

    for offset in range(episodes):
        env = CodeEnv(seed=seed + offset, max_steps=steps, max_run_tests=3)
        _ = env.reset()
        done = False
        info = {}
        while not done:
            action = random.choice(actions)
            total_actions += 1
            _obs, _reward, done, info = env.step(action)
            if info.get("tool_ok"):
                validity_hits += 1
            if info.get("action_id") == 0:
                run_tests_invocations += 1
        if info.get("fail_count", 1) == 0:
            solved += 1

    pass_rate = solved / max(1, episodes)
    action_validity = validity_hits / max(1, total_actions)
    return {
        "episodes": episodes,
        "pass_rate": float(pass_rate),
        "action_validity": float(action_validity),
        "avg_run_tests": float(run_tests_invocations / max(1, episodes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze baseline metrics")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--toy-episodes", type=int, default=10)
    parser.add_argument("--code-episodes", type=int, default=5)
    parser.add_argument("--decode-steps", type=int, default=128)
    args = parser.parse_args()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "timestamp_utc": timestamp,
        "seed": args.seed,
        "toy_env": _run_toyenv_random(args.seed, episodes=args.toy_episodes),
        "code_env": _run_codeenv_random(args.seed, episodes=args.code_episodes),
        "serve_decode_cpu": _measure_serve_decode(args.seed, steps=args.decode_steps),
    }

    out_dir = Path("artifacts") / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"baseline_{timestamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = Path("docs") / "eval_baseline.md"
    md.write_text(
        "\n".join(
            [
                "# Evaluation Baseline",
                "",
                f"- Timestamp (UTC): `{timestamp}`",
                f"- Seed: `{args.seed}`",
                f"- Artifact: `{out_path.as_posix()}`",
                "",
                "## Summary",
                f"- ToyEnv mean_reward: `{payload['toy_env']['mean_reward']:.4f}`",
                f"- CodeEnv pass_rate: `{payload['code_env']['pass_rate']:.4f}`",
                f"- CodeEnv action_validity: `{payload['code_env']['action_validity']:.4f}`",
                f"- Serve decode tokens/s (CPU): `{payload['serve_decode_cpu']['tokens_per_s']:.2f}`",
                "",
                "## Notes",
                "- Baseline freeze before breaking phases.",
                "- Re-run: `python scripts/freeze_baseline.py`.",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
