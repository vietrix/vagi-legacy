#!/usr/bin/env python3
"""Shared helpers for vAGI foundation/post-training scripts."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import torch

from core.foundation import FoundationConfig


def parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1]
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_simple_yaml(path: str | Path) -> dict[str, Any]:
    """Parse a subset of YAML (key/value + nested objects by indentation)."""
    source = Path(path)
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(0, root)]

    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if ":" not in line:
            continue

        indent = len(line) - len(line.lstrip(" "))
        key_text, value_text = line.strip().split(":", 1)
        key = key_text.strip()
        value = value_text.strip()

        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if value == "":
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent + 2, child))
        else:
            current[key] = parse_scalar(value)

    return root


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str | None) -> torch.device:
    if name:
        return torch.device(str(name))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_file(path: str | Path | None) -> str:
    if path is None:
        return ""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return ""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_foundation_config(settings: dict[str, Any]) -> FoundationConfig:
    cfg = FoundationConfig(
        model_id=str(settings.get("model_id", "vAGI-foundation-v1")),
        model_family=str(settings.get("model_family", "vAGI")),
        dense_first=bool(settings.get("dense_first", True)),
        enable_multimodal=bool(settings.get("enable_multimodal", False)),
        max_text_length=int(settings.get("max_text_length", 8192)),
    )

    # Optional overrides for small local experiments.
    v2 = cfg.v2
    if "hidden_size" in settings:
        v2.hidden_size = int(settings["hidden_size"])
        v2.mla.hidden_size = v2.hidden_size
        v2.moe.hidden_size = v2.hidden_size
    if "num_hidden_layers" in settings:
        v2.num_hidden_layers = int(settings["num_hidden_layers"])
    if "vocab_size" in settings:
        v2.vocab_size = int(settings["vocab_size"])
        if v2.tie_word_embeddings:
            v2.tie_word_embeddings = True
    if "intermediate_size" in settings:
        v2.moe.intermediate_size = int(settings["intermediate_size"])
    if "max_text_length" in settings:
        v2.mla.max_position_embeddings = max(
            int(v2.mla.max_position_embeddings),
            int(settings["max_text_length"]),
        )
    return cfg


def random_lm_batch(
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    if vocab_size <= 2:
        raise ValueError("vocab_size must be > 2")
    data = torch.randint(
        low=1,
        high=vocab_size,
        size=(batch_size, seq_len),
        dtype=torch.long,
        device=device,
    )
    return data


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def encode_text(text: str, *, vocab_size: int, max_len: int) -> list[int]:
    if vocab_size <= 2:
        raise ValueError("vocab_size must be > 2")
    raw = text.encode("utf-8", errors="ignore")
    ids = [1 + (b % (vocab_size - 1)) for b in raw[:max_len]]
    if not ids:
        ids = [1]
    return ids


def cycle_records(records: list[dict[str, Any]], *, step: int, batch_size: int) -> list[dict[str, Any]]:
    if not records:
        raise ValueError("records must be non-empty")
    offset = (step * batch_size) % len(records)
    out: list[dict[str, Any]] = []
    for idx in range(batch_size):
        out.append(records[(offset + idx) % len(records)])
    return out


def text_from_record(record: dict[str, Any], *, prefer_keys: Iterable[str]) -> str:
    for key in prefer_keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if "messages" in record and isinstance(record["messages"], list):
        chunks = []
        for item in record["messages"]:
            if isinstance(item, dict):
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    chunks.append(content.strip())
        if chunks:
            return "\n".join(chunks)
    return ""


def pad_batch(sequences: list[list[int]], *, pad_id: int = 0, device: torch.device) -> torch.Tensor:
    max_len = max(len(seq) for seq in sequences)
    batch = torch.full((len(sequences), max_len), fill_value=pad_id, dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return batch
