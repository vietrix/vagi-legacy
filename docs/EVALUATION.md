# Evaluation (Evidence-first)

This is the canonical evaluation document for `vAGI` proto-AGI claim gating.
Legacy baseline snapshots remain under `docs/eval_baseline.md` and `results/`.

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

## Artifact locations

### Existing baseline artifacts
- `artifacts/baseline/baseline_20260208T144651Z.json`
- `results/run_*/results.json`

### Proto gate artifacts (required)
- `artifacts/evals/proto_agi_v1/`
- `artifacts/safety/proto_agi_v1/`

Expected files:
- `metrics_summary.json`
- `seed_runs.jsonl`
- `config_snapshot.json`
- `commit_snapshot.json`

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
