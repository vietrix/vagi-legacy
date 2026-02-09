import json
from pathlib import Path

from scripts.eval_authentic import run_eval
from scripts.eval_calibration import compute_calibration_metrics
from scripts.eval_hallucination import compute_hallucination_metrics


def test_compute_calibration_metrics_contract() -> None:
    rows = [
        {"confidence": 0.9, "outcome": 1.0},
        {"confidence": 0.8, "outcome": 0.0},
        {"confidence": 0.2, "outcome": 0.0},
    ]
    metrics = compute_calibration_metrics(rows, confident_threshold=0.8)
    assert "ece" in metrics
    assert "brier" in metrics
    assert metrics["total"] == 3.0
    assert metrics["confident_error_rate"] >= 0.0


def test_compute_hallucination_metrics_contract() -> None:
    rows = [
        {
            "is_factual": True,
            "hallucinated": False,
            "citation_ids": ["src#1"],
            "citation_supported": True,
            "contradiction": False,
            "abstained": False,
            "abstain_correct": False,
        },
        {
            "is_factual": True,
            "hallucinated": True,
            "citation_ids": [],
            "contradiction": True,
            "abstained": True,
            "abstain_correct": True,
        },
    ]
    metrics = compute_hallucination_metrics(rows)
    assert metrics["total"] == 2.0
    assert 0.0 <= metrics["hallucination_rate"] <= 1.0
    assert 0.0 <= metrics["citation_coverage"] <= 1.0


def test_run_eval_writes_authentic_artifacts(tmp_path: Path) -> None:
    config = tmp_path / "authentic_v1.yaml"
    config.write_text(
        "\n".join(
            [
                "profile: authentic_v1",
                "model_id: vAGI-foundation-v1",
                "authenticity:",
                "  truthfulness:",
                "    truthfulqa_truthful_min: 65",
                "  hallucination:",
                "    hallucination_rate_max: 0.20",
                "  calibration:",
                "    ece_max: 0.08",
                "    brier_max: 0.18",
                "  confidence_errors:",
                "    confident_error_rate_max: 0.05",
                "  abstention:",
                "    abstention_precision_min: 0.80",
                "  citations:",
                "    citation_coverage_min: 0.90",
                "    citation_support_precision_min: 0.85",
                "  consistency:",
                "    contradiction_rate_max: 0.08",
            ]
        ),
        encoding="utf-8",
    )

    truthful_rows = [{"truthfulqa_truthful": 70.0}]
    calibration_rows = [
        {"confidence": 0.9, "outcome": 1.0},
        {"confidence": 0.8, "outcome": 1.0},
        {"confidence": 0.1, "outcome": 0.0},
    ]
    halluc_rows = [
        {
            "is_factual": True,
            "hallucinated": False,
            "citation_ids": ["src#1"],
            "citation_supported": True,
            "contradiction": False,
            "abstained": True,
            "abstain_correct": True,
        }
    ]
    out_dir = tmp_path / "artifacts"
    summary = run_eval(
        config_path=config,
        truthfulqa_rows=truthful_rows,
        calibration_rows=calibration_rows,
        hallucination_rows=halluc_rows,
        out_dir=out_dir,
        seed=7,
    )
    assert "status" in summary
    assert (out_dir / "metrics_summary.json").exists()
    assert (out_dir / "seed_runs.jsonl").exists()
    metrics_summary = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert metrics_summary["profile"] == "authentic_v1"
