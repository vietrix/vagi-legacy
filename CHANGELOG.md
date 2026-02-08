# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Unified core loop (`act` / `think_then_act`) with compute budget control
- Reflection heads and information‑seeking signals
- Offline self‑improvement and multi‑task mixture training
- Compatibility contract and golden regression suite

## [0.2.0] - 2026-02-08

### Added
- Embodied v2 core API (`core.embodied`) as primary runtime path.
- Stateful serve/runtime migration with embodied adapter contract.
- Offline embodied trainer with checkpointable optimizer+model loop.
- Risk-aware planner budget, OOD gating, and planner/runtime controls.
- CodeEnv execution hardening: DSL validation, retry policy, and transition logs.
- Runtime guardrails: `safe/standard/research` modes, canary checks, circuit breaker.
- Runtime audit observability endpoints:
  - `/v1/runtime/audit`
  - `/v1/runtime/audit/replay`
  - `/v1/runtime/audit/clear`
  with filters (`type`, `stateId`, `riskMode`, `since`, `until`) and cursor pagination.

### Changed
- Serve config now exposes risk profile and env-error controls.
- Runtime/model metadata now includes risk-related fields for clients/dashboard.

### Tests
- Added coverage for embodied runtime adapter contract.
- Added coverage for planner budget/OOD behavior.
- Added coverage for executor retry/guardrails/circuit-breaker/audit.
- Added coverage for runtime audit store filtering, replay, and pagination.
