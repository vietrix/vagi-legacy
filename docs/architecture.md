# Architecture (Source of Truth)

This document is the canonical architecture reference for `vAGI`.
Claims about capability must point to artifacts under `artifacts/` or `results/`.

## Design Layers

### 1) Foundation Core (canonical)
- Package: `core/foundation/`
- Public classes:
  - `FoundationConfig`
  - `FoundationModel`
  - `FoundationState`
  - `FoundationPretrainBatch`, `FoundationPostTrainBatch`, `FoundationEvalBatch`
- Backend:
  - `core/architecture/modeling_vagi.py` remains the transformer backend.
  - `core/foundation/config.py` enforces dense-first mode for `vAGI-foundation-v1`.

### 2) Runtime/Agent Layers
- Primary runtime path:
  - `core/embodied/` (world-model/agent control)
  - `serve/app/main.py` + `serve/runtime/adapters/core.py`
- OpenAI-compatible chat surface:
  - `POST /v1/chat/completions` is hosted on `serve/app/main.py` router stack.
- Authenticity layer on chat surface:
  - strict policy with citation/retrieval/abstain branches
  - output extension `vagi_auth` for confidence/uncertainty/citations
  - runtime audit events `chat_completion` include authenticity telemetry
- `EmbodiedModel` now instantiates `FoundationModel` as the canonical text core backend.

### 3) Legacy compatibility layers
- `core/base` and `core/agi` are compatibility namespaces.
- Deprecation warnings remain active.
- `serve/api.py` is a compatibility wrapper around `serve.app.main:createApp`.
- New training/runtime entrypoints should use `core/foundation` and/or `core/embodied`.

## Foundation Contract

### Input/Output
- Text input:
  - `input_ids`: `(B, T)` with `torch.long`
- Output:
  - `logits`: `(B, T, vocab_size)`
  - `state`: cache state for autoregressive continuation
  - `loss` (optional when labels provided)
  - `moe_aux_loss` (optional backend auxiliary)

### Checkpoint schema (v1)
- `checkpoint_version`
- `model_family`
- `model_id`
- `training_stage`
- `tokenizer_sha`
- `data_manifest_sha`
- `eval_manifest_sha`
- `seed`
- `notes`

Implemented in `core/foundation/checkpoint.py`.

## Multimodal Scope (current)
- Digital multimodal adapters are in `core/foundation/multimodal.py`.
- Scope in this phase is digital text/image/document only.
- Physical robotics/embodied hardware is out-of-scope for proto release.

## Evidence-first policy
- Architecture claims are valid only when backed by:
  - executable tests
  - reproducible benchmark artifacts
  - explicit seed/config metadata
- Claim document:
  - `docs/claims/proto_agi_v1.md`
