from pathlib import Path

from scripts.train_foundation import run_foundation_training
from scripts.train_multimodal_adapter import run_multimodal_adapter_train
from scripts.train_post_dpo import run_post_dpo
from scripts.train_post_grpo import run_post_grpo
from scripts.train_post_sft import run_post_sft


def _tiny_foundation_settings(tmp_path: Path) -> dict:
    return {
        "model_id": "vAGI-foundation-v1",
        "model_family": "vAGI",
        "dense_first": True,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "vocab_size": 64,
        "seed": 7,
        "device": "cpu",
        "steps": 1,
        "batch_size": 2,
        "seq_len": 16,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "log_every": 1,
        "data_manifest_path": "",
        "eval_manifest_path": "",
        "save_path": str(tmp_path / "foundation.pt"),
    }


def test_foundation_train_smoke(tmp_path: Path) -> None:
    settings = _tiny_foundation_settings(tmp_path)
    summary = run_foundation_training(settings)
    ckpt = tmp_path / "foundation.pt"
    assert ckpt.exists()
    assert summary["stage"] == "pretrain"
    assert summary["steps"] == 1


def test_post_training_scripts_smoke(tmp_path: Path) -> None:
    base = _tiny_foundation_settings(tmp_path)
    base["save_path"] = str(tmp_path / "foundation_base.pt")
    run_foundation_training(base)

    sft_summary = run_post_sft(
        {
            **base,
            "model": str(tmp_path / "foundation_base.pt"),
            "save_path": str(tmp_path / "post_sft.pt"),
            "steps": 1,
        }
    )
    assert sft_summary["stage"] == "post_sft"
    assert (tmp_path / "post_sft.pt").exists()

    dpo_summary = run_post_dpo(
        {
            **base,
            "model": str(tmp_path / "foundation_base.pt"),
            "save_path": str(tmp_path / "post_dpo.pt"),
            "steps": 1,
            "beta": 0.1,
        }
    )
    assert dpo_summary["stage"] == "post_dpo"
    assert (tmp_path / "post_dpo.pt").exists()

    grpo_summary = run_post_grpo(
        {
            **base,
            "model": str(tmp_path / "foundation_base.pt"),
            "save_path": str(tmp_path / "post_grpo.pt"),
            "steps": 1,
            "kl_coef": 0.05,
        }
    )
    assert grpo_summary["stage"] == "post_grpo"
    assert (tmp_path / "post_grpo.pt").exists()


def test_multimodal_adapter_smoke(tmp_path: Path) -> None:
    summary = run_multimodal_adapter_train(
        {
            "model_id": "vAGI-foundation-v1",
            "seed": 7,
            "device": "cpu",
            "steps": 1,
            "batch_size": 2,
            "hidden_size": 32,
            "image_size": 16,
            "image_channels": 3,
            "document_vocab_size": 128,
            "document_max_length": 8,
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "log_every": 1,
            "save_path": str(tmp_path / "multimodal.pt"),
        }
    )
    assert summary["stage"] == "multimodal_adapter"
    assert (tmp_path / "multimodal.pt").exists()
