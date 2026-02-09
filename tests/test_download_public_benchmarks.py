import pytest

from scripts.eval.download_public_benchmarks import (
    BenchmarkDatasetSpec,
    build_manifest,
    download_dataset_snapshot,
    parse_dataset_args,
)


def test_parse_dataset_args_validates_aliases() -> None:
    specs = parse_dataset_args("gsm8k,truthfulqa")
    assert [item.alias for item in specs] == ["gsm8k", "truthfulqa"]
    with pytest.raises(ValueError):
        parse_dataset_args("not_exist")


def test_download_dataset_snapshot_writes_jsonl_with_hash(tmp_path) -> None:
    spec = BenchmarkDatasetSpec(alias="demo", dataset="demo/ds", config="default", split="test")

    calls = {"count": 0}

    def fake_loader(dataset, config, split, streaming=False):  # noqa: ANN001
        calls["count"] += 1
        assert dataset == "demo/ds"
        assert config == "default"
        assert split == "test"
        return [
            {"id": 1, "question": "q1"},
            {"id": 2, "question": "q2"},
        ]

    entry = download_dataset_snapshot(
        spec,
        output_root=tmp_path,
        max_samples=1,
        overwrite=False,
        streaming=False,
        loader=fake_loader,
        license_resolver=lambda _: "mit",
    )
    assert calls["count"] == 1
    assert entry["status"] == "downloaded"
    assert entry["rows"] == 1
    assert len(entry["sha256"]) == 64


def test_download_dataset_snapshot_resume_uses_cached_file(tmp_path) -> None:
    spec = BenchmarkDatasetSpec(alias="demo", dataset="demo/ds", config="default", split="test")

    def fake_loader(dataset, config, split, streaming=False):  # noqa: ANN001
        return [{"id": 1}, {"id": 2}]

    first = download_dataset_snapshot(
        spec,
        output_root=tmp_path,
        max_samples=0,
        overwrite=False,
        streaming=False,
        loader=fake_loader,
        license_resolver=lambda _: "mit",
    )
    assert first["status"] == "downloaded"

    def fail_loader(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("loader should not be called on cached run")

    second = download_dataset_snapshot(
        spec,
        output_root=tmp_path,
        max_samples=0,
        overwrite=False,
        streaming=False,
        loader=fail_loader,
        license_resolver=lambda _: "mit",
    )
    assert second["status"] == "cached"
    assert second["sha256"] == first["sha256"]

    manifest = build_manifest([first, second])
    assert manifest["profile"] == "public_benchmarks"
    assert len(manifest["manifest_sha256"]) == 64

