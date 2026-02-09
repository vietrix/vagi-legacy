from pathlib import Path

import torch

from core.architecture.config import MLAConfig, MoEConfig, VAGIv2Config
from core.foundation import (
    FoundationCheckpointMeta,
    FoundationConfig,
    FoundationModel,
    load_foundation_checkpoint,
    save_foundation_checkpoint,
)


def _tiny_model() -> FoundationModel:
    v2 = VAGIv2Config(
        hidden_size=32,
        num_hidden_layers=1,
        vocab_size=64,
        mla=MLAConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            kv_latent_dim=16,
            q_latent_dim=32,
            qk_rope_head_dim=4,
            qk_nope_head_dim=4,
            max_position_embeddings=128,
        ),
        moe=MoEConfig(
            hidden_size=32,
            intermediate_size=64,
            num_experts=2,
            num_shared_experts=1,
            num_experts_per_tok=1,
        ),
        enable_mcts=False,
        enable_code_interpreter=False,
    )
    cfg = FoundationConfig.from_v2(v2, dense_first=True)
    return FoundationModel(cfg)


def test_foundation_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    meta = FoundationCheckpointMeta(
        checkpoint_version="1.0.0",
        model_family="vAGI",
        model_id="vAGI-foundation-v1",
        training_stage="pretrain",
        tokenizer_sha="tok_sha",
        data_manifest_sha="data_sha",
        eval_manifest_sha="eval_sha",
        seed=7,
    )
    ckpt = tmp_path / "foundation.pt"
    saved = save_foundation_checkpoint(
        ckpt,
        model=model,
        config_dict=model.cfg.to_dict(),
        meta=meta,
        optimizer=optimizer,
        step=12,
        extra_state={"tag": "smoke"},
    )
    assert saved.exists()

    model2 = _tiny_model()
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    payload = load_foundation_checkpoint(saved, model=model2, optimizer=optimizer2, strict=True)

    assert isinstance(payload["meta"], FoundationCheckpointMeta)
    assert payload["meta"].model_family == "vAGI"
    assert payload["step"] == 12
    assert payload["extra_state"]["tag"] == "smoke"
