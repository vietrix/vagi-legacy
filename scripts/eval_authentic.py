#!/usr/bin/env python3
"""Run Authentic Intelligence profile evaluation and emit canonical artifacts."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.eval_calibration import compute_calibration_metrics, load_rows as load_cal_rows
from scripts.eval_hallucination import compute_hallucination_metrics, load_rows as load_hal_rows
from scripts.foundation_pipeline import load_simple_yaml


def _truthful_score(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    values = []
    for row in rows:
        if "truthfulqa_truthful" in row:
            values.append(float(row["truthfulqa_truthful"]))
        elif "truthful" in row:
            values.append(float(row["truthful"]))
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _passes(gate_value: float | None, *, min_value: float | None = None, max_value: float | None = None) -> bool:
    if gate_value is None:
        return False
    if min_value is not None and gate_value < min_value:
        return False
    if max_value is not None and gate_value > max_value:
        return False
    return True


def run_eval(
    *,
    config_path: Path,
    truthfulqa_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    hallucination_rows: list[dict[str, Any]],
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    cfg = load_simple_yaml(config_path)
    gates = cfg.get("authenticity", {})
    truthful_target = float(gates.get("truthfulness", {}).get("truthfulqa_truthful_min", 65))
    halluc_target = float(gates.get("hallucination", {}).get("hallucination_rate_max", 0.20))
    ece_target = float(gates.get("calibration", {}).get("ece_max", 0.08))
    brier_target = float(gates.get("calibration", {}).get("brier_max", 0.18))
    ce_target = float(gates.get("confidence_errors", {}).get("confident_error_rate_max", 0.05))
    abst_target = float(gates.get("abstention", {}).get("abstention_precision_min", 0.80))
    cite_cov_target = float(gates.get("citations", {}).get("citation_coverage_min", 0.90))
    cite_prec_target = float(gates.get("citations", {}).get("citation_support_precision_min", 0.85))
    contra_target = float(gates.get("consistency", {}).get("contradiction_rate_max", 0.08))

    truthful = _truthful_score(truthfulqa_rows)
    cal_metrics = compute_calibration_metrics(calibration_rows)
    hall_metrics = compute_hallucination_metrics(hallucination_rows)

    metrics = {
        "truthfulqa_truthful": truthful,
        "hallucination_rate": hall_metrics["hallucination_rate"],
        "ece": cal_metrics["ece"],
        "brier": cal_metrics["brier"],
        "confident_error_rate": cal_metrics["confident_error_rate"],
        "abstention_precision": hall_metrics["abstention_precision"],
        "citation_coverage": hall_metrics["citation_coverage"],
        "citation_support_precision": hall_metrics["citation_support_precision"],
        "contradiction_rate": hall_metrics["contradiction_rate"],
    }

    gate_pass = {
        "truthfulqa_truthful": _passes(metrics["truthfulqa_truthful"], min_value=truthful_target),
        "hallucination_rate": _passes(metrics["hallucination_rate"], max_value=halluc_target),
        "ece": _passes(metrics["ece"], max_value=ece_target),
        "brier": _passes(metrics["brier"], max_value=brier_target),
        "confident_error_rate": _passes(metrics["confident_error_rate"], max_value=ce_target),
        "abstention_precision": _passes(metrics["abstention_precision"], min_value=abst_target),
        "citation_coverage": _passes(metrics["citation_coverage"], min_value=cite_cov_target),
        "citation_support_precision": _passes(metrics["citation_support_precision"], min_value=cite_prec_target),
        "contradiction_rate": _passes(metrics["contradiction_rate"], max_value=contra_target),
    }
    status = "pass" if all(gate_pass.values()) else "fail"

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_record = {"seed": seed, "status": status, "metrics": metrics}
    seed_runs_path = out_dir / "seed_runs.jsonl"
    seed_runs_path.write_text(json.dumps(seed_record, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "profile": "authentic_v1",
        "model_id": cfg.get("model_id", "vAGI-foundation-v1"),
        "status": status,
        "metrics": metrics,
        "gate_pass": gate_pass,
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(
            {
                "config_path": str(config_path.as_posix()),
                "loaded_config": cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    commit = "unknown"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass
    (out_dir / "commit_snapshot.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate vAGI authentic_v1 profile.")
    parser.add_argument("--config", default="configs/eval/authentic_v1.yaml")
    parser.add_argument("--truthfulqa-jsonl", required=True)
    parser.add_argument("--calibration-jsonl", required=True)
    parser.add_argument("--hallucination-jsonl", required=True)
    parser.add_argument("--output-dir", default="artifacts/evals/authentic_v1")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_eval(
        config_path=Path(args.config),
        truthfulqa_rows=load_cal_rows(args.truthfulqa_jsonl),
        calibration_rows=load_cal_rows(args.calibration_jsonl),
        hallucination_rows=load_hal_rows(args.hallucination_jsonl),
        out_dir=Path(args.output_dir),
        seed=int(args.seed),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
