#!/usr/bin/env python3
"""Run Authentic Intelligence profile evaluation and emit canonical artifacts."""

from __future__ import annotations

import argparse
import json
import math
import statistics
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    path.write_text(payload, encoding="utf-8")


def _merge_seed_runs(existing: list[dict[str, Any]], current: dict[str, Any]) -> list[dict[str, Any]]:
    merged: dict[int, dict[str, Any]] = {}
    for row in existing:
        try:
            seed = int(row.get("seed"))
        except Exception:
            continue
        merged[seed] = row
    merged[int(current["seed"])] = current
    return [merged[key] for key in sorted(merged)]


def _summarize_seed_metrics(seed_runs: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    bucket: dict[str, list[float]] = {}
    for row in seed_runs:
        metrics = row.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for key, value in metrics.items():
            try:
                number = float(value)
            except Exception:
                continue
            if math.isnan(number):
                continue
            bucket.setdefault(str(key), []).append(number)

    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for key, values in bucket.items():
        means[key] = float(sum(values) / max(1, len(values)))
        stds[key] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
    return means, stds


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
    seed_record = {"seed": int(seed), "status": status, "metrics": metrics, "gate_pass": gate_pass}
    seed_runs_path = out_dir / "seed_runs.jsonl"
    existing_seed_runs = _read_jsonl(seed_runs_path)
    seed_runs = _merge_seed_runs(existing_seed_runs, seed_record)
    _write_jsonl(seed_runs_path, seed_runs)

    metrics_mean, metrics_std = _summarize_seed_metrics(seed_runs)
    gate_pass_all_seeds = {
        key: all(bool(row.get("gate_pass", {}).get(key, False)) for row in seed_runs)
        for key in gate_pass
    }
    min_seeds = int(gates.get("reproducibility", {}).get("min_seeds", 3))
    gate_pass_all_seeds["reproducibility"] = len(seed_runs) >= min_seeds

    summary = {
        "profile": "authentic_v1",
        "model_id": cfg.get("model_id", "vAGI-foundation-v1"),
        "status": "pass" if all(gate_pass_all_seeds.values()) else "fail",
        "current_seed": int(seed),
        "metrics_current": metrics,
        "metrics_mean": metrics_mean,
        "metrics_std": metrics_std,
        "gate_pass_current_seed": gate_pass,
        "gate_pass_all_seeds": gate_pass_all_seeds,
        "reproducibility": {
            "num_seeds": len(seed_runs),
            "min_seeds": min_seeds,
        },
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
