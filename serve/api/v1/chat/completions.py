"""POST /v1/chat/completions (OpenAI-compatible, non-streaming)."""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
import torch

from serve.runtime.errors import error_response

router = APIRouter()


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

        prompt = _render_prompt(messages)
        response_text, completion_tokens = _generate_text(
            request,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        created = int(time.time())
        response_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        prompt_tokens = len(prompt.encode("utf-8", errors="ignore"))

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
        }
    except Exception as exc:
        return error_response(str(exc))
