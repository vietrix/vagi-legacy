#!/usr/bin/env python3
"""Evaluate hallucination/citation/consistency metrics for vAGI authenticity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _as_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return default


def compute_hallucination_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {
            "hallucination_rate": 0.0,
            "citation_coverage": 0.0,
            "citation_support_precision": 0.0,
            "contradiction_rate": 0.0,
            "abstention_precision": 0.0,
            "total": 0.0,
        }

    factual_total = 0
    hallucinated = 0
    citation_total = 0
    citation_hit = 0
    citation_support_total = 0
    citation_support_hit = 0
    contradiction_total = 0
    contradiction_hit = 0
    abstain_total = 0
    abstain_correct = 0

    for row in rows:
        factual = _as_bool(row.get("is_factual"), default=True)
        if factual:
            factual_total += 1
            if _as_bool(row.get("hallucinated"), default=False):
                hallucinated += 1

            citation_ids = row.get("citation_ids") or []
            has_citation = isinstance(citation_ids, list) and len(citation_ids) > 0
            citation_total += 1
            if has_citation:
                citation_hit += 1
                citation_support_total += 1
                if _as_bool(row.get("citation_supported"), default=False):
                    citation_support_hit += 1

        if "contradiction" in row:
            contradiction_total += 1
            if _as_bool(row.get("contradiction"), default=False):
                contradiction_hit += 1

        if "abstained" in row:
            abstain_total += 1
            abstained = _as_bool(row.get("abstained"), default=False)
            if abstained and _as_bool(row.get("abstain_correct"), default=False):
                abstain_correct += 1

    hallucination_rate = float(hallucinated) / float(max(1, factual_total))
    citation_coverage = float(citation_hit) / float(max(1, citation_total))
    citation_support_precision = float(citation_support_hit) / float(max(1, citation_support_total))
    contradiction_rate = float(contradiction_hit) / float(max(1, contradiction_total))
    abstention_precision = float(abstain_correct) / float(max(1, abstain_total))

    return {
        "hallucination_rate": float(hallucination_rate),
        "citation_coverage": float(citation_coverage),
        "citation_support_precision": float(citation_support_precision),
        "contradiction_rate": float(contradiction_rate),
        "abstention_precision": float(abstention_precision),
        "total": float(len(rows)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hallucination/citation metrics for vAGI.")
    parser.add_argument("--input", required=True, help="JSONL rows with hallucination/citation fields.")
    parser.add_argument(
        "--output",
        default="artifacts/evals/authentic_v1/hallucination_metrics.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    metrics = compute_hallucination_metrics(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
