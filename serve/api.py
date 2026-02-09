"""Legacy entrypoint kept for compatibility with `uvicorn serve.api:app`."""

from __future__ import annotations

import warnings

import torch

from serve.app.main import createApp


warnings.warn(
    "`serve.api` is deprecated. Use `serve.app.main:createApp` instead.",
    DeprecationWarning,
    stacklevel=2,
)


class ModelManager:
    """Compatibility shim for legacy tests/tools importing `serve.api.ModelManager`."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cpu")
        self.is_vagi = False
        self.is_embodied = False

    async def _generate_vagi_stream(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ):
        if self.model is None or self.tokenizer is None:
            return

        ids = self.tokenizer.encode(prompt, max_length=512)
        generated = list(ids)
        in_thinking = True

        with torch.no_grad():
            if self.is_embodied and hasattr(self.model, "prefill_text") and hasattr(self.model, "step_text"):
                x = torch.tensor([generated[-512:]], dtype=torch.long, device=self.device)
                prefill = self.model.prefill_text(x)
                logits = prefill.get("lm_logits")
                state = prefill.get("state")
                if logits is None or state is None:
                    return

                for idx in range(max_tokens):
                    if idx > 0:
                        step_in = torch.tensor([[generated[-1]]], dtype=torch.long, device=self.device)
                        step_out = self.model.step_text(step_in, state)
                        logits = step_out.get("lm_logits")
                        state = step_out.get("state")
                        if logits is None or state is None:
                            break

                    if temperature > 0:
                        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
                        next_tok = torch.multinomial(probs, 1).item()
                    else:
                        next_tok = int(torch.argmax(logits[0, -1], dim=-1).item())

                    if next_tok == 0:
                        break

                    generated.append(next_tok)
                    token_text = self.tokenizer.decode([next_tok])
                    if "</think>" in token_text:
                        in_thinking = False
                    yield token_text, in_thinking
                return

            # Non-embodied fallback: emit decoded argmax token(s).
            for _ in range(max_tokens):
                x = torch.tensor([generated[-512:]], dtype=torch.long, device=self.device)
                out = self.model(input_ids=x)
                logits = out.get("logits") if isinstance(out, dict) else out
                if logits is None:
                    break
                if temperature > 0:
                    probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
                    next_tok = torch.multinomial(probs, 1).item()
                else:
                    next_tok = int(torch.argmax(logits[0, -1], dim=-1).item())
                if next_tok == 0:
                    break
                generated.append(next_tok)
                yield self.tokenizer.decode([next_tok]), False


app = createApp()


__all__ = ["app", "createApp", "ModelManager"]
