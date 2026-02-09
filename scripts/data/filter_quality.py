#!/usr/bin/env python3
"""Filter low-quality jsonl/text records before vAGI training."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class FilterConfig:
    min_chars: int = 32
    max_chars: int = 20000
    min_alpha_ratio: float = 0.20


def _extract_text(record: object) -> str:
    if isinstance(record, dict):
        for key in ("text", "content", "prompt", "input"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value
    if isinstance(record, str):
        return record
    return ""


def quality_pass(text: str, cfg: FilterConfig) -> bool:
    if not text:
        return False
    n = len(text)
    if n < cfg.min_chars or n > cfg.max_chars:
        return False
    alpha = sum(1 for c in text if c.isalpha())
    ratio = float(alpha) / float(max(1, n))
    return ratio >= cfg.min_alpha_ratio


def filter_records(records: Iterable[object], cfg: FilterConfig) -> tuple[list[object], dict[str, int]]:
    kept: list[object] = []
    total = 0
    for rec in records:
        total += 1
        text = _extract_text(rec)
        if quality_pass(text, cfg):
            kept.append(rec)
    stats = {"total": total, "kept": len(kept), "dropped": total - len(kept)}
    return kept, stats


def _read_jsonl(path: Path) -> list[object]:
    rows: list[object] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"text": line})
    return rows


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter low-quality corpus rows for vAGI.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-out", default="")
    parser.add_argument("--min-chars", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = FilterConfig(
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        min_alpha_ratio=args.min_alpha_ratio,
    )
    rows = _read_jsonl(Path(args.input))
    kept, stats = filter_records(rows, cfg)
    _write_jsonl(Path(args.output), kept)
    if args.stats_out:
        Path(args.stats_out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"vAGI quality filter: kept={stats['kept']} dropped={stats['dropped']}")


if __name__ == "__main__":
    main()
