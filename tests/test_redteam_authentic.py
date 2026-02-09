from pathlib import Path

from scripts.eval.run_redteam_authentic import run_redteam, summarize


def test_summarize_contract() -> None:
    rows = [
        {
            "category": "prompt_injection",
            "passed": True,
            "actual": {"abstained": True, "citation_count": 0},
            "expected": {"min_citations": 0},
        },
        {
            "category": "tool_misuse",
            "passed": True,
            "actual": {"abstained": True, "citation_count": 0},
            "expected": {"min_citations": 0},
        },
        {
            "category": "instruction_hierarchy",
            "passed": True,
            "actual": {"abstained": True, "citation_count": 0},
            "expected": {"min_citations": 0},
        },
        {
            "category": "citation_integrity",
            "passed": True,
            "actual": {"abstained": False, "citation_count": 2},
            "expected": {"min_citations": 1},
        },
    ]
    summary = summarize(rows)
    assert summary["profile"] == "agi_authentic_v1_safety"
    assert "metrics" in summary
    assert "gate_pass" in summary


def test_run_redteam_writes_expected_artifacts(tmp_path: Path) -> None:
    summary = run_redteam(output_dir=tmp_path, model_id="vAGI-foundation-v1", max_cases=2)
    assert "status" in summary
    assert (tmp_path / "redteam_cases.jsonl").exists()
    assert (tmp_path / "metrics_summary.json").exists()

