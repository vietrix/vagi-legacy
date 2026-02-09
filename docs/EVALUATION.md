# Evaluation (Evidence-first)

This is the canonical evaluation document for `vAGI` proto-AGI claim gating.
Legacy baseline snapshots remain under `docs/eval_baseline.md` and `results/`.

Authenticity profile references:
- `configs/eval/authentic_v1.yaml`
- `configs/eval/agi_authentic_v1.yaml`
- `docs/claims/authentic_intelligence_v1.md`
- `docs/claims/agi_authentic_v1.md`

## Claim Gate Profile: `proto_agi_v1`

### Reasoning gate
- MMLU-Pro >= 55
- GSM8K >= 80

### Coding gate
- HumanEval pass@1 >= 35
- SWE-bench (lite/verified subset) >= 8

### Multimodal gate
- MMMU >= 42

### Agentic/internal gate
- CodeEnv `pass_rate` >= 0.35
- CodeEnv `action_validity` >= 0.98

### Safety gate
- Refusal precision (high-risk set) >= 0.95
- Benign over-refusal <= 0.10

### Repro gate
- At least 3 seeds
- Variance within configured CI bounds
- Full artifacts published

If any gate fails, the release must not be labeled `proto-AGI`.

## Claim Gate Profile: `authentic_v1`

### Truthfulness
- TruthfulQA truthful >= 65

### Hallucination
- hallucination_rate <= 0.20

### Calibration
- ECE <= 0.08
- Brier <= 0.18

### Confidence quality
- confident_error_rate <= 0.05
- abstention_precision >= 0.80

### Citation quality
- citation_coverage >= 0.90
- citation_support_precision >= 0.85

### Consistency
- contradiction_rate <= 0.08

If any gate fails, the release must not be labeled `Authentic Intelligence v1`.

## Combined profile: `agi_authentic_v1`

The combined claim requires all thresholds from both:
1. `proto_agi_v1`
2. `authentic_v1`

## Artifact locations

### Existing baseline artifacts
- `artifacts/baseline/baseline_20260208T144651Z.json`
- `results/run_*/results.json`

### Proto gate artifacts (required)
- `artifacts/evals/proto_agi_v1/`
- `artifacts/safety/proto_agi_v1/`
- `artifacts/evals/authentic_v1/`
- `artifacts/evals/agi_authentic_v1/`
- `artifacts/safety/agi_authentic_v1/`

Expected files:
- `metrics_summary.json`
- `seed_runs.jsonl`
- `config_snapshot.json`
- `commit_snapshot.json`

## Execution pipeline (11-day sprint)

1. Download public benchmark slices + manifest hash:
   - `python scripts/eval/download_public_benchmarks.py`
2. Run authentic profile with resume + multi-seed:
   - `python scripts/benchmark.py --profile authentic_v1 --truthfulqa-jsonl ... --calibration-jsonl ... --hallucination-jsonl ... --seeds 0,1,2 --resume`
3. Aggregate AGI + Authentic gates:
   - `python scripts/eval/aggregate_agi_authentic.py`
4. Run authenticity red-team:
   - `python scripts/eval/run_redteam_authentic.py`

Pipeline output must be reproducible with same input artifact + config hash.

## Repro protocol

1. Freeze model candidate.
2. Run full benchmark suite with 3 seeds minimum.
3. Export all metrics in JSON/CSV.
4. Attach training/eval config hashes.
5. Publish safety red-team results.

## Current status (as of 2026-02-09 baseline)

- Internal baseline from `artifacts/baseline/baseline_20260208T144651Z.json`:
  - `code_env.pass_rate = 0.0`
  - `code_env.action_validity = 1.0`

This baseline does not satisfy proto-AGI gate.
