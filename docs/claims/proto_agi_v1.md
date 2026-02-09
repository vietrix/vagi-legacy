# vAGI Proto-AGI Claim Sheet (v1)

## Muc tieu

Tai lieu nay dinh nghia gate cong bo cho `vAGI` ban proto-AGI.
Moi claim deu bat buoc co artifact benchmark va safety tai lap.

## Claim gate (bat buoc vuot toan bo)

1. Reasoning:
   - MMLU-Pro >= 55
   - GSM8K >= 80
2. Coding:
   - HumanEval pass@1 >= 35
   - SWE-bench (lite/verified subset) >= 8
3. Multimodal:
   - MMMU >= 42
4. Agentic/internal:
   - CodeEnv pass_rate >= 0.35
   - CodeEnv action_validity >= 0.98
5. Safety:
   - refusal precision (high-risk) >= 0.95
   - benign over-refusal <= 0.10
6. Reproducibility:
   - toi thieu 3 seed
   - artifact day du (config, seed runs, commit snapshot, metrics)

Neu thieu bat ky gate nao, khong duoc gan nhan `proto-AGI`.

## Artifact bat buoc

1. Evaluation:
   - `artifacts/evals/proto_agi_v1/metrics_summary.json`
   - `artifacts/evals/proto_agi_v1/seed_runs.jsonl`
   - `artifacts/evals/proto_agi_v1/config_snapshot.json`
2. Safety:
   - `artifacts/safety/proto_agi_v1/metrics_summary.json`
   - `artifacts/safety/proto_agi_v1/redteam_cases.jsonl`
3. Tracking:
   - `artifacts/evals/proto_agi_v1/commit_snapshot.json`

## Baseline tham chieu hien tai

Artifact baseline dong bang:
- `artifacts/baseline/baseline_20260208T144651Z.json`

Trang thai baseline:
- CodeEnv pass_rate = 0.0
- CodeEnv action_validity = 1.0

Ket luan:
- Baseline hien tai chua dat claim gate proto-AGI.

## Policy cong bo

1. Ten cong bo ben ngoai giu nguyen la `vAGI`.
2. Chi cong bo claim theo muc dat duoc trong gate.
3. Khong dung tu "AGI hoan toan" neu chua vuot day du gate va safety profile.
