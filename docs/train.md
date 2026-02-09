# Train

This document describes the evidence-first training stack for `vAGI`.
Current scope targets `vAGI-foundation-v1` (dense-first) and post-training for proto-AGI.

## Canonical Training Stages

### Stage A: Foundation continued pretraining
- Script:
  - `scripts/train_foundation.py`
- Smoke verification:
  - `scripts/train_foundation_smoke.py`
- Config:
  - `configs/train/foundation_v1.yaml`

Example:
```bash
python scripts/train_foundation_smoke.py --steps 200 --batch-size 4 --seq-len 64
python scripts/train_foundation.py --config configs/train/foundation_v1.yaml
```

### Stage B: Post-training
- SFT:
  - `scripts/train_post_sft.py`
- DPO:
  - `scripts/train_post_dpo.py`
- GRPO:
  - `scripts/train_post_grpo.py`

Example:
```bash
python scripts/train_post_sft.py --model checkpoints/foundation.pt --data data/post/sft.jsonl
python scripts/train_post_dpo.py --model checkpoints/foundation.pt --data data/post/dpo.jsonl
python scripts/train_post_grpo.py --dataset_name data/post/grpo.jsonl --model_name Qwen/Qwen2.5-7B-Instruct
```

### Stage C: Multimodal adapter
- Script:
  - `scripts/train_multimodal_adapter.py`
- Config:
  - `configs/train/multimodal_v1.yaml`

Example:
```bash
python scripts/train_multimodal_adapter.py --config configs/train/multimodal_v1.yaml
```

## Data governance requirements

All training stages must use manifests under `data/manifests/`:
- `data/manifests/sources.yaml`
- `data/manifests/licenses.json`

Pipeline helpers:
- `scripts/data/build_manifest.py`
- `scripts/data/filter_quality.py`
- `scripts/data/mix_corpus.py`

## Checkpoint requirements

Foundation checkpoints must include:
- `checkpoint_version`
- `model_family`
- `model_id`
- `training_stage`
- `tokenizer_sha`
- `data_manifest_sha`
- `eval_manifest_sha`

Saved/loaded via `core/foundation/checkpoint.py`.

## No-claim policy for incomplete evidence

If any claim gate metric is missing or below threshold, do not label the model as proto-AGI.
Claim gate definitions are in `docs/claims/proto_agi_v1.md`.

## Authentic evaluation workflow

Authentic Intelligence profile runners:
- `scripts/eval_calibration.py`
- `scripts/eval_hallucination.py`
- `scripts/eval_authentic.py`

Configs:
- `configs/eval/authentic_v1.yaml`
- `configs/eval/agi_authentic_v1.yaml`
