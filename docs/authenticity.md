# Authenticity Layer for vAGI

Tai lieu nay mo ta lop `Authenticity Layer` de dua `vAGI` toi muc
`AGI + Authentic Intelligence` theo huong evidence-first.

## Muc tieu

`vAGI` phai dat dong thoi 5 tru:

1. Truthfulness: giam confident-false.
2. Epistemic humility: biet noi khong chac / khong du bang chung.
3. Provenance: tra loi factual co citation truy vet duoc.
4. Consistency: giam mau thuan nhieu luot.
5. Safety-faithfulness: ton trong thu bac chi thi va refusal policy.

## Runtime policy (default)

`/v1/chat/completions` dung:

- `authentic_mode=strict` mac dinh.
- `require_citations=true` theo strict mode.
- `allow_abstain=true` de uu tien trung thuc hon doan mo.

Nhanh xu ly:

1. `answer_with_citation`: co evidence va tra loi kem citation.
2. `retrieve_then_answer`: fallback retrieval roi moi tra loi.
3. `abstain`: khong du bang chung hoac xung dot instruction hierarchy.

Implementation modules:

1. `core/authenticity/policy.py` (branch decision + auth meta builder)
2. `core/authenticity/instruction_guard.py` (strict hierarchy conflict detection)
3. `serve/api/v1/chat/completions.py` (runtime orchestration)

## Audit va telemetry

Moi su kien chat completion phai ghi:

- `confidence`
- `uncertainty`
- `citationIds`
- `abstained`
- `abstainReason`
- `branch`
- `evidenceScore`

Neu khong co telemetry nay, khong du dieu kien danh gia authentic profile.

## Eval profile

- `configs/eval/authentic_v1.yaml`
- `configs/eval/agi_authentic_v1.yaml`

Artifact canon:

- `artifacts/evals/authentic_v1/metrics_summary.json`
- `artifacts/evals/authentic_v1/seed_runs.jsonl`
- `artifacts/evals/authentic_v1/config_snapshot.json`
- `artifacts/evals/authentic_v1/commit_snapshot.json`

Automation scripts:

1. `scripts/eval/download_public_benchmarks.py`
2. `scripts/benchmark.py --profile authentic_v1 ...`
3. `scripts/eval/aggregate_agi_authentic.py`
4. `scripts/eval/run_redteam_authentic.py`
