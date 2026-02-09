#!/usr/bin/env python3
"""Mix Vietnamese/English corpora with deterministic ratios for vAGI."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def mix_rows(
    vi_rows: list[dict],
    en_rows: list[dict],
    *,
    vi_ratio: float,
    seed: int,
    total_samples: int | None = None,
) -> list[dict]:
    if not (0.0 <= vi_ratio <= 1.0):
        raise ValueError("vi_ratio must be in [0, 1]")
    rng = random.Random(seed)
    vi = list(vi_rows)
    en = list(en_rows)
    rng.shuffle(vi)
    rng.shuffle(en)

    target = total_samples if total_samples is not None else (len(vi) + len(en))
    vi_target = int(round(target * vi_ratio))
    en_target = max(0, target - vi_target)

    vi_take = vi[: min(len(vi), vi_target)]
    en_take = en[: min(len(en), en_target)]

    for row in vi_take:
        row.setdefault("language", "vi")
    for row in en_take:
        row.setdefault("language", "en")

    mixed = vi_take + en_take
    rng.shuffle(mixed)
    return mixed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mix vi/en corpora for vAGI.")
    parser.add_argument("--vi-input", required=True)
    parser.add_argument("--en-input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vi-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--total-samples", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vi_rows = _read_jsonl(Path(args.vi_input))
    en_rows = _read_jsonl(Path(args.en_input))
    target = None if args.total_samples <= 0 else int(args.total_samples)
    mixed = mix_rows(
        vi_rows,
        en_rows,
        vi_ratio=args.vi_ratio,
        seed=args.seed,
        total_samples=target,
    )
    _write_jsonl(Path(args.output), mixed)
    print(f"vAGI corpus mixed: {len(mixed)} rows")


if __name__ == "__main__":
    main()
