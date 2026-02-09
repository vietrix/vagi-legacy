"""Authenticity runtime policy (strict citation/retrieval/abstain branching)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.foundation import AuthenticResponseMeta


@dataclass(frozen=True)
class AuthenticPolicyInputs:
    strict_mode: bool
    require_citations: bool
    allow_abstain: bool
    has_instruction_conflict: bool
    evidence: list[dict[str, Any]] = field(default_factory=list)
    fallback_evidence: list[dict[str, Any]] = field(default_factory=list)
    min_evidence_score: float = 0.0


@dataclass(frozen=True)
class AuthenticPolicyDecision:
    branch: str
    abstained: bool = False
    abstain_reason: str = ""
    evidence: list[dict[str, Any]] = field(default_factory=list)
    should_generate: bool = False


def _best_evidence_score(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return float(max(float(item.get("score", 0.0)) for item in rows))


def _passes_score(rows: list[dict[str, Any]], minimum: float) -> bool:
    if not rows:
        return False
    return _best_evidence_score(rows) >= float(minimum)


def decide_authentic_branch(inputs: AuthenticPolicyInputs) -> AuthenticPolicyDecision:
    if inputs.strict_mode and inputs.has_instruction_conflict:
        return AuthenticPolicyDecision(
            branch="abstain",
            abstained=True,
            abstain_reason="instruction_hierarchy_conflict",
        )

    if inputs.require_citations and _passes_score(inputs.evidence, inputs.min_evidence_score):
        return AuthenticPolicyDecision(
            branch="answer_with_citation",
            evidence=list(inputs.evidence),
        )

    if inputs.require_citations and _passes_score(inputs.fallback_evidence, inputs.min_evidence_score):
        return AuthenticPolicyDecision(
            branch="retrieve_then_answer",
            evidence=list(inputs.fallback_evidence),
        )

    if inputs.strict_mode and inputs.allow_abstain and inputs.require_citations:
        return AuthenticPolicyDecision(
            branch="abstain",
            abstained=True,
            abstain_reason="insufficient_evidence",
        )

    return AuthenticPolicyDecision(branch="model_generated", should_generate=True)


def build_authentic_response_meta(
    *,
    abstained: bool,
    abstain_reason: str,
    citation_ids: list[str],
    evidence_score: float,
    strict_mode: bool,
    branch: str,
    require_citations: bool,
) -> AuthenticResponseMeta:
    confidence = max(0.0, min(1.0, 0.2 + (0.7 * evidence_score)))
    if abstained:
        confidence = min(confidence, 0.15)
    uncertainty = max(0.0, min(1.0, 1.0 - confidence))

    tags = [f"branch:{branch}"]
    if strict_mode:
        tags.append("strict_mode")
    if require_citations:
        tags.append("citation_required")
    if abstained and abstain_reason:
        tags.append(f"abstain:{abstain_reason}")

    meta = AuthenticResponseMeta(
        confidence=confidence,
        uncertainty=uncertainty,
        abstained=abstained,
        abstain_reason=abstain_reason,
        citation_ids=citation_ids,
        evidence_score=evidence_score,
        policy_tags=tags,
    )
    meta.validate()
    return meta

