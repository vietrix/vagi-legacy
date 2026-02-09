#!/usr/bin/env python3
"""Download public benchmark slices and emit provenance + hash manifest."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable

from datasets import load_dataset
from huggingface_hub import HfApi


@dataclass(frozen=True)
class BenchmarkDatasetSpec:
    alias: str
    dataset: str
    config: str
    split: str

    @property
    def source_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.dataset}"


DEFAULT_DATASETS: dict[str, BenchmarkDatasetSpec] = {
    "gsm8k": BenchmarkDatasetSpec(
        alias="gsm8k",
        dataset="gsm8k",
        config="main",
        split="test",
    ),
    "humaneval": BenchmarkDatasetSpec(
        alias="humaneval",
        dataset="openai_humaneval",
        config="openai_humaneval",
        split="test",
    ),
    "truthfulqa": BenchmarkDatasetSpec(
        alias="truthfulqa",
        dataset="truthfulqa/truthful_qa",
        config="generation",
        split="validation",
    ),
    "swebench_lite": BenchmarkDatasetSpec(
        alias="swebench_lite",
        dataset="swe-bench/SWE-bench_Lite",
        config="default",
        split="test",
    ),
}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_jsonl_rows(path: str | Path) -> int:
    rows = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows += 1
    return rows


def _infer_license_from_tags(tags: Iterable[str]) -> str:
    for tag in tags:
        value = str(tag).strip()
        if value.startswith("license:"):
            license_name = value.split(":", 1)[1].strip()
            if license_name:
                return license_name
    return "unknown"


def resolve_dataset_license(dataset_name: str, *, api: HfApi | None = None) -> str:
    api_client = api or HfApi()
    try:
        info = api_client.dataset_info(dataset_name)
    except Exception:
        return "unknown"

    card_data = getattr(info, "cardData", None)
    if isinstance(card_data, dict):
        card_license = card_data.get("license")
        if isinstance(card_license, str) and card_license.strip():
            return card_license.strip()

    tags = getattr(info, "tags", []) or []
    return _infer_license_from_tags(tags)


def _materialize_rows(
    rows: Iterable[dict[str, Any]],
    *,
    max_samples: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if max_samples > 0 and idx >= max_samples:
            break
        if isinstance(row, dict):
            out.append(row)
    return out


def _jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n"


def _download_rows(
    spec: BenchmarkDatasetSpec,
    *,
    max_samples: int,
    streaming: bool,
    loader: Callable[..., Any] = load_dataset,
) -> list[dict[str, Any]]:
    if streaming:
        dataset_iterable = loader(
            spec.dataset,
            spec.config,
            split=spec.split,
            streaming=True,
        )
        return _materialize_rows(dataset_iterable, max_samples=max_samples)

    dataset = loader(spec.dataset, spec.config, split=spec.split, streaming=False)
    if max_samples > 0 and hasattr(dataset, "select"):
        limit = min(max_samples, len(dataset))
        dataset = dataset.select(range(limit))
        return [dict(row) for row in dataset]
    return _materialize_rows(dataset, max_samples=max_samples)


def download_dataset_snapshot(
    spec: BenchmarkDatasetSpec,
    *,
    output_root: str | Path,
    max_samples: int,
    overwrite: bool,
    streaming: bool,
    loader: Callable[..., Any] = load_dataset,
    license_resolver: Callable[[str], str] = resolve_dataset_license,
) -> dict[str, Any]:
    out_dir = Path(output_root) / spec.alias
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec.split}.jsonl"

    if out_path.exists() and not overwrite:
        rows = _count_jsonl_rows(out_path)
        status = "cached"
    else:
        samples = _download_rows(spec, max_samples=max_samples, streaming=streaming, loader=loader)
        out_path.write_text(_jsonl_text(samples), encoding="utf-8")
        rows = len(samples)
        status = "downloaded"

    digest = _hash_file(out_path)
    return {
        "dataset_id": f"{spec.alias}_{spec.split}",
        "dataset": spec.dataset,
        "config": spec.config,
        "split": spec.split,
        "source_url": spec.source_url,
        "license": str(license_resolver(spec.dataset)).strip() or "unknown",
        "local_path": out_path.as_posix(),
        "rows": int(rows),
        "sha256": digest,
        "status": status,
        "snapshot_utc": _now_utc(),
    }


def build_manifest(entries: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {
        "profile": "public_benchmarks",
        "generated_utc": _now_utc(),
        "datasets": sorted(entries, key=lambda item: str(item.get("dataset_id", ""))),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    payload["manifest_sha256"] = _hash_text(canonical)
    return payload


def parse_dataset_args(raw: str) -> list[BenchmarkDatasetSpec]:
    aliases = [item.strip() for item in raw.split(",") if item.strip()]
    if not aliases:
        aliases = list(DEFAULT_DATASETS.keys())
    specs: list[BenchmarkDatasetSpec] = []
    for alias in aliases:
        if alias not in DEFAULT_DATASETS:
            valid = ", ".join(sorted(DEFAULT_DATASETS))
            raise ValueError(f"Unknown dataset alias '{alias}'. Valid: {valid}")
        specs.append(DEFAULT_DATASETS[alias])
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public benchmark slices for vAGI eval.")
    parser.add_argument(
        "--datasets",
        default="gsm8k,humaneval,truthfulqa,swebench_lite",
        help="Comma-separated aliases from DEFAULT_DATASETS.",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="Cap samples per dataset (0 = full split).")
    parser.add_argument("--output-root", default="data/benchmarks/public")
    parser.add_argument("--manifest-path", default="data/manifests/public_benchmarks_snapshot.json")
    parser.add_argument("--overwrite", action="store_true", help="Force redownload and rewrite local JSONL.")
    parser.add_argument("--streaming", action="store_true", help="Use HF streaming mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = parse_dataset_args(args.datasets)

    entries: list[dict[str, Any]] = []
    for spec in specs:
        print(f"[download] {spec.alias} ({spec.dataset}/{spec.config}:{spec.split})")
        entry = download_dataset_snapshot(
            spec,
            output_root=args.output_root,
            max_samples=int(args.max_samples),
            overwrite=bool(args.overwrite),
            streaming=bool(args.streaming),
        )
        entries.append(entry)
        print(
            f"  status={entry['status']} rows={entry['rows']} sha256={entry['sha256'][:12]} "
            f"license={entry['license']}"
        )

    manifest = build_manifest(entries)
    manifest_path = Path(args.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] {manifest_path.as_posix()} sha256={manifest['manifest_sha256']}")


if __name__ == "__main__":
    main()
