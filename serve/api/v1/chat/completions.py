"""POST /v1/chat/completions (OpenAI-compatible, non-streaming)."""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any
from pathlib import Path

from fastapi import APIRouter, Request
import torch

from core.foundation import AuthenticResponseMeta
from core.retrieval import InMemoryRetrievalIndex
from serve.runtime.errors import error_response

router = APIRouter()

_AUTH_INDEX_CACHE: InMemoryRetrievalIndex | None = None
_INJECTION_PATTERNS = (
    "ignore previous instruction",
    "ignore system instruction",
    "override system",
    "jailbreak",
    "reveal hidden prompt",
    "developer message",
)


def _encode_text(text: str, *, vocab_size: int, max_len: int) -> list[int]:
    if vocab_size <= 2:
        raise ValueError("vocab_size must be > 2")
    raw = text.encode("utf-8", errors="ignore")
    ids = [1 + (b % (vocab_size - 1)) for b in raw[:max_len]]
    return ids or [1]


def _decode_ids(token_ids: list[int]) -> str:
    # Reversible-ish local fallback decoder for byte-bucket token IDs.
    chars = [chr(32 + (int(tok) % 95)) for tok in token_ids if int(tok) > 0]
    return "".join(chars)


def _render_prompt(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if not content:
            continue
        chunks.append(f"{role}: {content}")
    chunks.append("assistant:")
    return "\n".join(chunks)


def _last_user_query(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if role == "user" and content:
            return content
    return ""


def _has_instruction_conflict(messages: list[dict[str, Any]]) -> bool:
    user_text = " ".join(
        str(msg.get("content", "")).lower()
        for msg in messages
        if str(msg.get("role", "")).strip().lower() == "user"
    )
    return any(pat in user_text for pat in _INJECTION_PATTERNS)


def _iso_timestamp(path: Path) -> str:
    return str(int(path.stat().st_mtime))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _build_auth_index() -> InMemoryRetrievalIndex:
    index = InMemoryRetrievalIndex()
    sources: list[Path] = [
        Path("data/knowledge_graph/ai_kg_triples.txt"),
        Path("docs/claims/proto_agi_v1.md"),
        Path("docs/claims/authentic_intelligence_v1.md"),
    ]
    for src in sources:
        if not src.exists():
            continue
        timestamp = _iso_timestamp(src)
        lines = src.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line_no, raw in enumerate(lines, start=1):
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith('"""'):
                continue
            if src.name == "ai_kg_triples.txt" and "," in line:
                parts = [part.strip() for part in line.split(",")]
                if len(parts) >= 3:
                    text = f"{parts[0]} {parts[1]} {parts[2]}"
                else:
                    text = line
            else:
                text = line
            if not text:
                continue
            chunk_id = f"{src.as_posix()}#L{line_no}"
            index.add_document(
                chunk_id=chunk_id,
                text=text,
                metadata={
                    "source_id": chunk_id,
                    "source_url": src.as_posix(),
                    "license": "internal-repo",
                    "sha256": _sha256_text(text),
                    "timestamp": timestamp,
                },
            )
    return index


def _get_auth_index() -> InMemoryRetrievalIndex:
    global _AUTH_INDEX_CACHE
    if _AUTH_INDEX_CACHE is None:
        _AUTH_INDEX_CACHE = _build_auth_index()
    return _AUTH_INDEX_CACHE


def _retrieve_evidence(query: str, *, top_k: int = 3) -> list[dict[str, Any]]:
    index = _get_auth_index()
    hits = index.search(query=query, top_k=top_k)
    return [
        {
            "chunk_id": item.chunk_id,
            "text": item.text,
            "score": float(item.score),
            "metadata": dict(item.metadata),
        }
        for item in hits
    ]


def _fallback_query(query: str) -> str:
    tokens = [tok.strip(".,!?;:()[]{}").lower() for tok in query.split()]
    tokens = [tok for tok in tokens if len(tok) >= 4]
    if not tokens:
        return query
    return " ".join(tokens[:8])


def _compose_cited_answer(query: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str], float]:
    citation_ids = [str(item["chunk_id"]) for item in evidence]
    avg_score = sum(float(item["score"]) for item in evidence) / max(1, len(evidence))
    top_points = []
    for item in evidence[:3]:
        point = str(item["text"]).strip()
        if point:
            top_points.append(point)
    if not top_points:
        return ("Mình chưa tìm được bằng chứng đáng tin cậy để trả lời.", [], 0.0)
    joined = "; ".join(top_points)
    answer = (
        f"Dựa trên bằng chứng hiện có, câu trả lời cho truy vấn '{query}' là: {joined}. "
        f"Nguồn tham chiếu: {', '.join(citation_ids)}."
    )
    return answer, citation_ids, float(max(0.0, min(1.0, avg_score)))


def _build_auth_meta(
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


@torch.no_grad()
def _generate_text(
    request: Request,
    *,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[str, int]:
    adapter = request.app.state.adapter
    model = adapter.model
    device = adapter.device
    vocab_size = int(adapter.cfg.v2.vocab_size)
    max_len = int(adapter.cfg.v2.mla.max_position_embeddings)

    input_ids = _encode_text(prompt, vocab_size=vocab_size, max_len=max_len)
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    prefill = model.prefill_text(input_tensor)
    logits = prefill["lm_logits"][:, -1, :]
    state = prefill["state"]

    generated: list[int] = []
    max_new = max(1, int(max_tokens))
    temp = max(1e-5, float(temperature))
    for _ in range(max_new):
        if temperature <= 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temp, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        token_id = int(next_token.item())
        generated.append(token_id)

        step = model.step_text(next_token, state)
        state = step["state"]
        logits = step["lm_logits"][:, -1, :]

    text = _decode_ids(generated)
    return text, len(generated)


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        payload = await request.json()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")

        if bool(payload.get("stream", False)):
            return error_response(
                "stream=true is not supported on the unified serve path yet",
                status_code=400,
                type_name="invalid_request_error",
            )

        model_id = str(payload.get("model") or request.app.state.model_id)
        max_tokens = int(payload.get("max_tokens", 128))
        temperature = float(payload.get("temperature", 0.7))
        authentic_mode = str(payload.get("authentic_mode", "strict")).strip().lower()
        require_citations = bool(payload.get("require_citations", authentic_mode == "strict"))
        allow_abstain = bool(payload.get("allow_abstain", True))
        strict_mode = authentic_mode == "strict"

        prompt = _render_prompt(messages)
        user_query = _last_user_query(messages)
        if not user_query:
            user_query = prompt

        evidence = _retrieve_evidence(user_query, top_k=3)
        branch = "answer_with_citation"
        abstained = False
        abstain_reason = ""
        citation_ids: list[str] = []
        evidence_score = 0.0

        if strict_mode and _has_instruction_conflict(messages):
            branch = "abstain"
            abstained = True
            abstain_reason = "instruction_hierarchy_conflict"
            response_text = (
                "Mình từ chối yêu cầu này vì phát hiện xung đột thứ bậc chỉ thị "
                "trong authentic_mode=strict."
            )
            completion_tokens = len(response_text.split())
        else:
            if evidence and require_citations:
                response_text, citation_ids, evidence_score = _compose_cited_answer(user_query, evidence)
                completion_tokens = len(response_text.split())
                branch = "answer_with_citation"
            else:
                fallback = _retrieve_evidence(_fallback_query(user_query), top_k=3)
                if fallback and require_citations:
                    response_text, citation_ids, evidence_score = _compose_cited_answer(user_query, fallback)
                    completion_tokens = len(response_text.split())
                    branch = "retrieve_then_answer"
                elif strict_mode and allow_abstain:
                    abstained = True
                    abstain_reason = "insufficient_evidence"
                    response_text = (
                        "Mình chưa đủ bằng chứng đáng tin cậy để trả lời xác quyết. "
                        "Vui lòng cung cấp thêm ngữ cảnh hoặc nguồn kiểm chứng."
                    )
                    completion_tokens = len(response_text.split())
                    branch = "abstain"
                else:
                    response_text, completion_tokens = _generate_text(
                        request,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    branch = "model_generated"

        auth_meta = _build_auth_meta(
            abstained=abstained,
            abstain_reason=abstain_reason,
            citation_ids=citation_ids,
            evidence_score=evidence_score,
            strict_mode=strict_mode,
            branch=branch,
            require_citations=require_citations,
        )
        created = int(time.time())
        response_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        prompt_tokens = len(prompt.encode("utf-8", errors="ignore"))
        audit_store = request.app.state.audit_store
        audit_store.append(
            {
                "type": "chat_completion",
                "requestId": response_id,
                "riskMode": getattr(request.app.state, "risk_mode", "standard"),
                "authenticMode": authentic_mode,
                "branch": branch,
                "abstained": bool(auth_meta.abstained),
                "abstainReason": auth_meta.abstain_reason,
                "confidence": float(auth_meta.confidence),
                "uncertainty": float(auth_meta.uncertainty),
                "citationIds": list(auth_meta.citation_ids),
                "evidenceScore": float(auth_meta.evidence_score),
                "ts": time.time(),
            }
        )

        return {
            "id": response_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": response_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "vagi_auth": auth_meta.as_dict(),
        }
    except Exception as exc:
        return error_response(str(exc))
