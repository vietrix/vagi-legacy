import asyncio
import importlib.util
from pathlib import Path

import torch

_API_PATH = Path(__file__).resolve().parents[1] / "serve" / "api.py"
_SPEC = importlib.util.spec_from_file_location("serve_api_file", _API_PATH)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise RuntimeError("Unable to load serve/api.py")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
ModelManager = _MODULE.ModelManager


class _DummyTokenizer:
    def encode(self, prompt: str, max_length: int = 512):
        _ = (prompt, max_length)
        return [5, 6]

    def decode(self, ids):
        mapping = {0: "", 1: "A", 2: "B", 3: "</think>"}
        return mapping.get(int(ids[0]), "?")


class _DummyEmbodiedModel:
    def __init__(self):
        self.prefill_calls = 0
        self.step_calls = 0

    def prefill_text(self, input_ids: torch.Tensor):
        self.prefill_calls += 1
        logits = torch.zeros((1, input_ids.shape[1], 4), dtype=torch.float32, device=input_ids.device)
        logits[0, -1, 1] = 10.0
        return {"lm_logits": logits, "state": {"t": 0}}

    def step_text(self, input_ids: torch.Tensor, state):
        _ = input_ids
        self.step_calls += 1
        t = int(state["t"]) + 1
        logits = torch.zeros((1, 1, 4), dtype=torch.float32, device=input_ids.device)
        # second decoded token closes thinking, third emits EOS
        if t == 1:
            logits[0, -1, 3] = 10.0
        else:
            logits[0, -1, 0] = 10.0
        return {"lm_logits": logits, "state": {"t": t}}


def test_serve_stateful_decode_path() -> None:
    manager = ModelManager()
    manager.model = _DummyEmbodiedModel()
    manager.tokenizer = _DummyTokenizer()
    manager.device = torch.device("cpu")
    manager.is_vagi = True
    manager.is_embodied = True

    async def _collect():
        items = []
        async for token, is_thought in manager._generate_vagi_stream("hello", max_tokens=4, temperature=0.0):
            items.append((token, is_thought))
        return items

    chunks = asyncio.run(_collect())
    assert len(chunks) >= 1
    assert manager.model.prefill_calls == 1
    assert manager.model.step_calls >= 1
