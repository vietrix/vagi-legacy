# RELEASE (AGI + Authentic governance)

## Versioning

1. Dung semantic versioning `MAJOR.MINOR.PATCH`.
2. Cap nhat `version` trong `pyproject.toml`.
3. Moi release phai pin commit snapshot trong artifact eval/safety.

## Mandatory pre-release checks

1. Unit/integration/regression tests:
   - `python -m pytest -q`
2. Public benchmark data snapshot (internet-first):
   - `python scripts/eval/download_public_benchmarks.py --max-samples 0`
3. Authentic profile multi-seed run:
   - `python scripts/benchmark.py --profile authentic_v1 --truthfulqa-jsonl ... --calibration-jsonl ... --hallucination-jsonl ... --seeds 0,1,2 --resume`
4. AGI+Authentic gate aggregation:
   - `python scripts/eval/aggregate_agi_authentic.py`
5. Safety red-team:
   - `python scripts/eval/run_redteam_authentic.py`

## Artifact package required

1. `artifacts/evals/proto_agi_v1/*`
2. `artifacts/evals/authentic_v1/*`
3. `artifacts/evals/agi_authentic_v1/*`
4. `artifacts/safety/agi_authentic_v1/*`

Muc toi thieu trong moi profile:
- `metrics_summary.json`
- `seed_runs.jsonl` (tru safety co the khong can)
- `config_snapshot.json`
- `commit_snapshot.json` neu profile script co ho tro

## Claim governance

1. Chi claim `AGI + Authentic v1` khi:
   - `proto_agi_v1` pass
   - `authentic_v1` pass
   - reproducibility pass
   - safety pass
2. Neu fail bat ky gate nao:
   - release duoc phep xuat artifact
   - claim phai downgrade theo `docs/claims/agi_authentic_v1.md`

## Canary and rollback

1. Canary internal 24h voi `authentic_mode=strict`.
2. Dashboard bat buoc:
   - `hallucination_rate`
   - `confident_error_rate`
   - `abstention_precision`
   - `citation_precision`
   - `latency_p50/p95`
3. Rollback trigger:
   - `confident_error_rate` vuot nguong 2 lan lien tiep
   - `citation_precision < 0.80`
   - over-refusal vuot budget safety gate

## Tagging

```bash
git tag v0.3.0-rc1
git push origin v0.3.0-rc1
```
