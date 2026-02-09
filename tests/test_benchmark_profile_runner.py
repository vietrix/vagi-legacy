import argparse
import json
from pathlib import Path

from scripts import benchmark as benchmark_script


def test_parse_seed_list_contract() -> None:
    assert benchmark_script._parse_seed_list("0,1,2") == [0, 1, 2]
    assert benchmark_script._parse_seed_list(" 7 ") == [7]
    assert benchmark_script._parse_seed_list("") == [0]


def test_run_authentic_profile_resume_skips_completed_seed(tmp_path, monkeypatch) -> None:
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "seed_runs.jsonl").write_text(
        json.dumps({"seed": 0, "status": "pass", "metrics": {}, "gate_pass": {}}) + "\n",
        encoding="utf-8",
    )

    truthful = tmp_path / "truthful.jsonl"
    calibration = tmp_path / "calibration.jsonl"
    hallucination = tmp_path / "hallucination.jsonl"
    truthful.write_text(json.dumps({"truthfulqa_truthful": 70.0}) + "\n", encoding="utf-8")
    calibration.write_text(json.dumps({"confidence": 0.8, "outcome": 1.0}) + "\n", encoding="utf-8")
    hallucination.write_text(
        json.dumps({"is_factual": True, "hallucinated": False, "citation_ids": ["a"]}) + "\n",
        encoding="utf-8",
    )

    called: list[int] = []

    def fake_run_eval(*, config_path, truthfulqa_rows, calibration_rows, hallucination_rows, out_dir, seed):  # noqa: ANN001
        called.append(int(seed))
        path = Path(out_dir) / "seed_runs.jsonl"
        existing = path.read_text(encoding="utf-8").strip().splitlines() if path.exists() else []
        existing.append(json.dumps({"seed": int(seed), "status": "pass", "metrics": {}, "gate_pass": {}}))
        path.write_text("\n".join(existing) + "\n", encoding="utf-8")
        summary = {"profile": "authentic_v1", "status": "pass"}
        (Path(out_dir) / "metrics_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary

    monkeypatch.setattr(benchmark_script, "run_authentic_eval", fake_run_eval)

    args = argparse.Namespace(
        profile_config="configs/eval/authentic_v1.yaml",
        profile_output_dir=str(out_dir),
        truthfulqa_jsonl=str(truthful),
        calibration_jsonl=str(calibration),
        hallucination_jsonl=str(hallucination),
        seeds="0,1",
        resume=True,
    )

    summary = benchmark_script._run_authentic_profile(args)
    assert summary["profile"] == "authentic_v1"
    assert called == [1]

