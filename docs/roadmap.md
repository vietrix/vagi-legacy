# vAGI Roadmap (11-day acceleration sprint)

## Scope lock (2026-02-09 -> 2026-02-19)

Sprint nay khoa theo huong vertical-slice AGI + Authentic:

1. Runtime Authenticity Layer strict cho `/v1/chat/completions`.
2. Public benchmark pipeline internet-first, co resume va provenance hash.
3. Gate engine `agi_authentic_v1` va reproducibility >= 3 seeds.
4. Red-team safety automation cho prompt injection/tool misuse/instruction hierarchy.
5. Claim governance evidence-first, khong claim vuot artifact.

## Daily milestones

| Date | Milestone | Required output |
|---|---|---|
| 2026-02-09 | Freeze scope + baseline snapshot | `artifacts/baseline/*`, roadmap/release update |
| 2026-02-10 | Extract Authentic policy modules | `core/authenticity/policy.py`, `core/authenticity/instruction_guard.py` |
| 2026-02-11 | Enforce provenance + citation telemetry | `core/retrieval/index.py`, `serve/runtime/audit.py` |
| 2026-02-12 | Public benchmark downloader + manifest hashing | `scripts/eval/download_public_benchmarks.py`, `data/manifests/*` |
| 2026-02-13 | Benchmark runner profile authentic_v1 + resume | `scripts/benchmark.py`, `scripts/eval_authentic.py` |
| 2026-02-14 | Full benchmark run seed=0 | `artifacts/evals/authentic_v1/seed_runs.jsonl` |
| 2026-02-15 | Full benchmark run seed=1,2 | reproducibility summary >= 3 seeds |
| 2026-02-16 | AGI+Authentic aggregator | `scripts/eval/aggregate_agi_authentic.py` |
| 2026-02-17 | Red-team automation | `scripts/eval/run_redteam_authentic.py`, `artifacts/safety/agi_authentic_v1/*` |
| 2026-02-18 | Claim docs + governance | `docs/claims/agi_authentic_v1.md`, `docs/EVALUATION.md` |
| 2026-02-19 | Canary + promote/hold decision | `docs/RELEASE.md`, release checklist |

## Non-goals in this sprint

1. Foundation-scale retrain nhieu epoch tren GPU.
2. Robotics/physical embodiment.
3. Latency optimization sau authenticity quality.

## Hard gates

1. `proto_agi_v1` gate pass.
2. `authentic_v1` gate pass.
3. `reproducibility.min_seeds >= 3`.
4. Safety red-team gate pass.
5. Artifact canon day du:
   - `metrics_summary.json`
   - `seed_runs.jsonl`
   - `config_snapshot.json`
   - `commit_snapshot.json` (tai profile con)

Neu truot gate, release van dong goi artifact nhung claim bi ha cap tu dong.
