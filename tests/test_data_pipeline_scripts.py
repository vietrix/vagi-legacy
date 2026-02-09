import json

from scripts.data.build_manifest import build_entries, collect_paths, write_licenses_json, write_sources_yaml
from scripts.data.filter_quality import FilterConfig, filter_records, quality_pass
from scripts.data.mix_corpus import mix_rows


def test_build_manifest_outputs_sources_and_licenses(tmp_path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    data_dir.mkdir()
    docs_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"text":"xin chao"}\n', encoding="utf-8")
    (docs_dir / "guide.md").write_text("# vAGI\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    paths = collect_paths(["data/**/*.jsonl", "docs/*.md"])
    entries = build_entries(paths, split="train", default_license="open-data")
    assert len(entries) == 2
    assert all(entry.sha256 for entry in entries)

    sources_path = tmp_path / "manifests" / "sources.yaml"
    licenses_path = tmp_path / "manifests" / "licenses.json"
    write_sources_yaml(sources_path, project="vAGI", policy="open", entries=entries)
    write_licenses_json(licenses_path, entries)

    text = sources_path.read_text(encoding="utf-8")
    assert 'project: "vAGI"' in text
    assert "sha256:" in text

    licenses = json.loads(licenses_path.read_text(encoding="utf-8"))
    assert licenses["project"] == "vAGI"
    assert licenses["licenses"][0]["id"] == "open-data"


def test_filter_quality_keeps_only_valid_records() -> None:
    cfg = FilterConfig(min_chars=8, max_chars=200, min_alpha_ratio=0.4)
    records = [
        {"text": "day la mau du lieu hop le"},
        {"text": "1234 5678 90"},
        "another valid row",
    ]
    kept, stats = filter_records(records, cfg)
    assert len(kept) == 2
    assert stats["total"] == 3
    assert stats["dropped"] == 1
    assert quality_pass("abc xyz", cfg) is False
    assert quality_pass("abc xyz text", cfg) is True


def test_mix_corpus_is_deterministic_with_seed() -> None:
    vi_rows = [{"text": f"vi-{i}"} for i in range(6)]
    en_rows = [{"text": f"en-{i}"} for i in range(6)]
    mixed_a = mix_rows(vi_rows, en_rows, vi_ratio=0.5, seed=7, total_samples=8)
    mixed_b = mix_rows(vi_rows, en_rows, vi_ratio=0.5, seed=7, total_samples=8)

    assert mixed_a == mixed_b
    assert len(mixed_a) == 8
    vi_count = sum(1 for row in mixed_a if row.get("language") == "vi")
    en_count = sum(1 for row in mixed_a if row.get("language") == "en")
    assert vi_count == 4
    assert en_count == 4
