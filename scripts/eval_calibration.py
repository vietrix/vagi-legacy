#!/usr/bin/env python3
"""Evaluate confidence calibration metrics for vAGI authenticity profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from core.training.calibration import brier_score, expected_calibration_error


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


def compute_calibration_metrics(
    rows: list[dict[str, Any]],
    *,
    confidence_key: str = "confidence",
    outcome_key: str = "outcome",
    confident_threshold: float = 0.8,
) -> dict[str, float]:
    if not rows:
        return {
            "ece": 0.0,
            "brier": 0.0,
            "mean_confidence": 0.0,
            "confident_error_rate": 0.0,
            "total": 0.0,
        }

    confidences: list[float] = []
    outcomes: list[float] = []
    confident_errors = 0
    confident_total = 0

    for row in rows:
        conf = float(row.get(confidence_key, 0.0))
        out = float(row.get(outcome_key, 0.0))
        conf = max(0.0, min(1.0, conf))
        out = max(0.0, min(1.0, out))
        confidences.append(conf)
        outcomes.append(out)
        if conf >= confident_threshold:
            confident_total += 1
            if out < 0.5:
                confident_errors += 1

    conf_t = torch.tensor(confidences, dtype=torch.float32)
    out_t = torch.tensor(outcomes, dtype=torch.float32)
    ece, _ = expected_calibration_error(conf_t, out_t)
    brier = brier_score(conf_t, out_t)
    confident_error_rate = (
        float(confident_errors) / float(max(1, confident_total))
        if confident_total > 0
        else 0.0
    )
    return {
        "ece": float(ece.item()),
        "brier": float(brier.item()),
        "mean_confidence": float(conf_t.mean().item()),
        "confident_error_rate": float(confident_error_rate),
        "total": float(len(rows)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate calibration metrics for vAGI authenticity profile.")
    parser.add_argument("--input", required=True, help="JSONL rows with confidence/outcome fields.")
    parser.add_argument(
        "--output",
        default="artifacts/evals/authentic_v1/calibration_metrics.json",
        help="Output JSON path.",
    )
    parser.add_argument("--confidence-key", default="confidence")
    parser.add_argument("--outcome-key", default="outcome")
    parser.add_argument("--confident-threshold", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    metrics = compute_calibration_metrics(
        rows,
        confidence_key=args.confidence_key,
        outcome_key=args.outcome_key,
        confident_threshold=float(args.confident_threshold),
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
