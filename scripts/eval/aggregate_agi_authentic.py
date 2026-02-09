#!/usr/bin/env python3
"""Aggregate proto_agi_v1 + authentic_v1 into combined agi_authentic_v1 gate report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
from typing import Any

from scripts.foundation_pipeline import load_simple_yaml


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be object: {path}")
    return payload


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _flatten_numeric(prefix: str, payload: dict[str, Any], out: dict[str, float]) -> None:
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[str(key)] = float(value)
            out[name] = float(value)
        elif isinstance(value, dict):
            _flatten_numeric(name, value, out)


def _extract_metrics(summary: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for top_key in ("metrics", "metrics_mean", "metrics_current"):
        value = summary.get(top_key)
        if isinstance(value, dict):
            _flatten_numeric("", value, metrics)
    gates = summary.get("gates")
    if isinstance(gates, dict):
        _flatten_numeric("gates", gates, metrics)
    return metrics


def _metric_name_from_threshold(name: str) -> str:
    if name.endswith("_min"):
        return name[:-4]
    if name.endswith("_max"):
        return name[:-4]
    return name


def _evaluate_gate(metric_name: str, threshold_name: str, threshold_value: float, metrics: dict[str, float]) -> tuple[bool, float | None]:
    if metric_name in metrics:
        value = metrics[metric_name]
    else:
        value = metrics.get(f"gates.{metric_name}")
    if value is None:
        return False, None

    if threshold_name.endswith("_max"):
        return value <= threshold_value, value
    if threshold_name.endswith("_min"):
        return value >= threshold_value, value
    # Default: threshold represents a minimum capability score.
    return value >= threshold_value, value


def _seed_stats(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    seeds = sorted(
        {
            int(row.get("seed"))
            for row in seed_runs
            if row.get("seed") is not None
        }
    )
    values_by_metric: dict[str, list[float]] = {}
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
            values_by_metric.setdefault(str(key), []).append(number)

    variance: dict[str, float] = {}
    for key, values in values_by_metric.items():
        variance[key] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
    return {"num_seeds": len(seeds), "seeds": seeds, "stddev": variance}


def aggregate(
    *,
    config_path: Path,
    proto_summary: dict[str, Any],
    authentic_summary: dict[str, Any],
    proto_seed_runs: list[dict[str, Any]],
    authentic_seed_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = load_simple_yaml(config_path)
    gates = cfg.get("gates", {})
    agi_cfg = gates.get("agi", {})
    authentic_cfg = gates.get("authentic", {})
    repro_cfg = gates.get("reproducibility", {})
    min_seeds = int(repro_cfg.get("min_seeds", 3))

    proto_metrics = _extract_metrics(proto_summary)
    authentic_metrics = _extract_metrics(authentic_summary)

    gate_pass: dict[str, Any] = {"agi": {}, "authentic": {}}
    metric_values: dict[str, Any] = {"agi": {}, "authentic": {}}

    for section_name, section in agi_cfg.items():
        if not isinstance(section, dict):
            continue
        gate_pass["agi"][section_name] = {}
        metric_values["agi"][section_name] = {}
        for threshold_name, threshold_raw in section.items():
            threshold = float(threshold_raw)
            metric_name = _metric_name_from_threshold(str(threshold_name))
            passed, value = _evaluate_gate(metric_name, str(threshold_name), threshold, proto_metrics)
            gate_pass["agi"][section_name][threshold_name] = bool(passed)
            metric_values["agi"][section_name][threshold_name] = value

    for threshold_name, threshold_raw in authentic_cfg.items():
        threshold = float(threshold_raw)
        metric_name = _metric_name_from_threshold(str(threshold_name))
        passed, value = _evaluate_gate(metric_name, str(threshold_name), threshold, authentic_metrics)
        gate_pass["authentic"][threshold_name] = bool(passed)
        metric_values["authentic"][threshold_name] = value

    proto_seed = _seed_stats(proto_seed_runs)
    authentic_seed = _seed_stats(authentic_seed_runs)
    repro_pass = proto_seed["num_seeds"] >= min_seeds and authentic_seed["num_seeds"] >= min_seeds

    agi_pass = all(
        bool(result)
        for section in gate_pass["agi"].values()
        if isinstance(section, dict)
        for result in section.values()
    )
    authentic_pass = all(bool(result) for result in gate_pass["authentic"].values())
    final_status = "pass" if agi_pass and authentic_pass and repro_pass else "fail"

    return {
        "profile": "agi_authentic_v1",
        "model_id": cfg.get("model_id", "vAGI-foundation-v1"),
        "status": final_status,
        "gate_pass": {
            "agi": gate_pass["agi"],
            "authentic": gate_pass["authentic"],
            "reproducibility": repro_pass,
        },
        "gate_values": metric_values,
        "reproducibility": {
            "min_seeds": min_seeds,
            "proto": proto_seed,
            "authentic": authentic_seed,
        },
        "inputs": {
            "proto_profile": cfg.get("requires", {}).get("agi_profile", "proto_agi_v1"),
            "authentic_profile": cfg.get("requires", {}).get("authentic_profile", "authentic_v1"),
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate AGI + Authentic gate profile for vAGI.")
    parser.add_argument("--config", default="configs/eval/agi_authentic_v1.yaml")
    parser.add_argument("--proto-summary", default="artifacts/evals/proto_agi_v1/metrics_summary.json")
    parser.add_argument("--auth-summary", default="artifacts/evals/authentic_v1/metrics_summary.json")
    parser.add_argument("--proto-seed-runs", default="artifacts/evals/proto_agi_v1/seed_runs.jsonl")
    parser.add_argument("--auth-seed-runs", default="artifacts/evals/authentic_v1/seed_runs.jsonl")
    parser.add_argument("--output-dir", default="artifacts/evals/agi_authentic_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = aggregate(
        config_path=Path(args.config),
        proto_summary=_load_json(args.proto_summary),
        authentic_summary=_load_json(args.auth_summary),
        proto_seed_runs=_load_jsonl(args.proto_seed_runs),
        authentic_seed_runs=_load_jsonl(args.auth_seed_runs),
    )

    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(
            {
                "config_path": str(Path(args.config).as_posix()),
                "loaded_config": load_simple_yaml(args.config),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

