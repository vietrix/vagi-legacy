#!/usr/bin/env python3
"""Build immutable source/license manifests for vAGI data pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def guess_language(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".py", ".js", ".ts", ".go", ".rs", ".cpp", ".c", ".java"}:
        return "code"
    if ext in {".json", ".jsonl", ".txt", ".md", ".yaml", ".yml"}:
        return "vi-en"
    return "mixed"


@dataclass
class SourceEntry:
    source_id: str
    path: str
    split: str
    language: str
    license: str
    quality_score: float
    sha256: str
    bytes_size: int

    def to_yaml(self) -> str:
        return (
            f"  - id: {self.source_id}\n"
            f"    path: {self.path}\n"
            f"    split: {self.split}\n"
            f"    language: {self.language}\n"
            f"    license: {self.license}\n"
            f"    quality_score: {self.quality_score:.4f}\n"
            f"    sha256: {self.sha256}\n"
            f"    bytes_size: {self.bytes_size}\n"
        )


def collect_paths(patterns: Iterable[str]) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        found.extend(Path(".").glob(pattern))
    unique = sorted({p.resolve() for p in found if p.is_file()})
    return [Path(p) for p in unique]


def build_entries(
    paths: Iterable[Path],
    *,
    split: str,
    default_license: str,
) -> list[SourceEntry]:
    entries: list[SourceEntry] = []
    for p in paths:
        rel = p.relative_to(Path(".").resolve())
        entries.append(
            SourceEntry(
                source_id=rel.as_posix().replace("/", "_"),
                path=rel.as_posix(),
                split=split,
                language=guess_language(p),
                license=default_license,
                quality_score=1.0,
                sha256=sha256_file(p),
                bytes_size=p.stat().st_size,
            )
        )
    return entries


def write_sources_yaml(path: Path, *, project: str, policy: str, entries: list[SourceEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'version: "1.0"',
        f'project: "{project}"',
        f'policy: "{policy}"',
        "sources:",
    ]
    if not entries:
        lines.append("  []")
    else:
        for entry in entries:
            lines.append(entry.to_yaml().rstrip("\n"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_licenses_json(path: Path, entries: list[SourceEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    license_ids = sorted({entry.license for entry in entries})
    payload = {
        "version": "1.0",
        "project": "vAGI",
        "licenses": [
            {
                "id": lic,
                "allowed_use": ["training", "evaluation"],
                "distribution": "restricted",
            }
            for lic in license_ids
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build vAGI source/license manifests.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Glob patterns for input files, e.g. data/**/*.jsonl",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--default-license", default="UNKNOWN")
    parser.add_argument("--policy", default="open_data_plus_filtered_synthetic")
    parser.add_argument("--project", default="vAGI")
    parser.add_argument("--output-sources", default="data/manifests/sources.yaml")
    parser.add_argument("--output-licenses", default="data/manifests/licenses.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = collect_paths(args.inputs)
    entries = build_entries(paths, split=args.split, default_license=args.default_license)
    write_sources_yaml(
        Path(args.output_sources),
        project=args.project,
        policy=args.policy,
        entries=entries,
    )
    write_licenses_json(Path(args.output_licenses), entries)
    print(f"vAGI manifest built: {len(entries)} entries")


if __name__ == "__main__":
    main()
