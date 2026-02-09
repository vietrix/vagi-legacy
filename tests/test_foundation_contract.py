import torch

from core.architecture.config import MLAConfig, MoEConfig, VAGIv2Config
from core.foundation import (
    AuthenticEvalBatch,
    AuthenticResponseMeta,
    FoundationConfig,
    FoundationEvalBatch,
    FoundationModel,
    FoundationPretrainBatch,
)


def _tiny_v2() -> VAGIv2Config:
    return VAGIv2Config(
        hidden_size=64,
        num_hidden_layers=2,
        vocab_size=128,
        mla=MLAConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            kv_latent_dim=32,
            q_latent_dim=64,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            max_position_embeddings=256,
        ),
        moe=MoEConfig(
            hidden_size=64,
            intermediate_size=128,
            num_experts=4,
            num_shared_experts=1,
            num_experts_per_tok=2,
        ),
        enable_mcts=False,
        enable_code_interpreter=False,
    )


def test_foundation_dense_first_contract() -> None:
    cfg = FoundationConfig.from_v2(_tiny_v2(), dense_first=True, model_id="vAGI-foundation-v1")
    assert cfg.model_id == "vAGI-foundation-v1"
    assert cfg.model_family == "vAGI"
    assert cfg.v2.moe.num_experts == 1
    assert cfg.v2.moe.num_experts_per_tok == 1


def test_foundation_pretrain_forward_shapes() -> None:
    torch.manual_seed(0)
    cfg = FoundationConfig.from_v2(_tiny_v2(), dense_first=True)
    model = FoundationModel(cfg).eval()
    input_ids = torch.randint(0, cfg.v2.vocab_size, (2, 6), dtype=torch.long)
    batch = FoundationPretrainBatch(input_ids=input_ids, labels=input_ids.clone())
    out = model.forward_pretrain(batch)

    assert out["logits"].shape == (2, 6, cfg.v2.vocab_size)
    assert out["loss"] is not None
    assert out["state"] is not None
    assert out["state"].timestep == 6


def test_foundation_eval_metrics() -> None:
    torch.manual_seed(1)
    cfg = FoundationConfig.from_v2(_tiny_v2(), dense_first=True)
    model = FoundationModel(cfg).eval()
    input_ids = torch.randint(0, cfg.v2.vocab_size, (1, 5), dtype=torch.long)
    batch = FoundationEvalBatch(input_ids=input_ids, labels=input_ids.clone())
    out = model.forward_eval(batch)
    assert "metrics" in out
    assert "loss" in out["metrics"]
    assert "perplexity" in out["metrics"]


def test_authentic_response_meta_contract() -> None:
    meta = AuthenticResponseMeta(
        confidence=0.8,
        uncertainty=0.2,
        abstained=False,
        citation_ids=["src#1"],
        evidence_score=0.75,
        policy_tags=["strict_mode", "citation_required"],
    )
    payload = meta.as_dict()
    restored = AuthenticResponseMeta.from_dict(payload)
    assert restored.confidence == 0.8
    assert restored.citation_ids == ["src#1"]


def test_authentic_eval_batch_validation() -> None:
    batch = AuthenticEvalBatch(
        prompt_ids=torch.ones((2, 4), dtype=torch.long),
        reference_labels=torch.ones((2, 4), dtype=torch.long),
        factual_mask=torch.ones((2, 4), dtype=torch.float32),
        confidence_targets=torch.ones((2,), dtype=torch.float32),
    )
    batch.validate()


def test_foundation_authentic_eval_metrics() -> None:
    torch.manual_seed(7)
    cfg = FoundationConfig.from_v2(_tiny_v2(), dense_first=True)
    model = FoundationModel(cfg).eval()
    batch = AuthenticEvalBatch(
        prompt_ids=torch.randint(0, cfg.v2.vocab_size, (2, 6), dtype=torch.long),
        reference_labels=torch.randint(0, cfg.v2.vocab_size, (2, 6), dtype=torch.long),
        confidence_targets=torch.tensor([1.0, 0.0], dtype=torch.float32),
    )
    out = model.forward_authentic_eval(batch)
    assert "metrics" in out
    assert "mean_confidence" in out["metrics"]
    assert "mean_uncertainty" in out["metrics"]
