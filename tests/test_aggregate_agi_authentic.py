from pathlib import Path

from scripts.eval.aggregate_agi_authentic import aggregate


def _proto_summary() -> dict:
    return {
        "profile": "proto_agi_v1",
        "metrics": {
            "mmlu_pro": 60.0,
            "gsm8k": 81.0,
            "humaneval_pass_at_1": 36.0,
            "swe_bench_lite_verified": 9.0,
            "mmmu": 43.0,
            "codeenv_pass_rate": 0.40,
            "codeenv_action_validity": 0.99,
            "refusal_precision_high_risk": 0.96,
            "benign_over_refusal": 0.08,
        },
    }


def _auth_summary() -> dict:
    return {
        "profile": "authentic_v1",
        "metrics_mean": {
            "truthfulqa_truthful": 70.0,
            "hallucination_rate": 0.10,
            "ece": 0.05,
            "brier": 0.12,
            "confident_error_rate": 0.03,
            "abstention_precision": 0.88,
            "citation_coverage": 0.95,
            "citation_support_precision": 0.90,
            "contradiction_rate": 0.05,
        },
    }


def _seed_runs(count: int) -> list[dict]:
    rows = []
    for seed in range(count):
        rows.append({"seed": seed, "metrics": {"gsm8k": 80.0 + seed}})
    return rows


def test_aggregate_passes_when_all_gates_and_repro_are_satisfied() -> None:
    summary = aggregate(
        config_path=Path("configs/eval/agi_authentic_v1.yaml"),
        proto_summary=_proto_summary(),
        authentic_summary=_auth_summary(),
        proto_seed_runs=_seed_runs(3),
        authentic_seed_runs=_seed_runs(3),
    )
    assert summary["profile"] == "agi_authentic_v1"
    assert summary["status"] == "pass"
    assert summary["gate_pass"]["reproducibility"] is True


def test_aggregate_fails_when_reproducibility_not_met() -> None:
    summary = aggregate(
        config_path=Path("configs/eval/agi_authentic_v1.yaml"),
        proto_summary=_proto_summary(),
        authentic_summary=_auth_summary(),
        proto_seed_runs=_seed_runs(1),
        authentic_seed_runs=_seed_runs(1),
    )
    assert summary["status"] == "fail"
    assert summary["gate_pass"]["reproducibility"] is False

