import torch

from core.architecture.config import MLAConfig, MoEConfig, VAGIv2Config
from core.embodied import EmbodiedConfig, EmbodiedModel, EmbodiedTrainer, make_synthetic_transition_batch


def _tiny_cfg() -> EmbodiedConfig:
    v2 = VAGIv2Config(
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
    return EmbodiedConfig(
        v2=v2,
        obs_dim=16,
        action_type_dim=9,
        action_arg_vocab=64,
        action_arg_length=16,
        memory_slots=4,
        dropout=0.0,
        uncertainty_samples=1,
    )


def test_embodied_training_multitask_step_stable() -> None:
    cfg = _tiny_cfg()
    model = EmbodiedModel(cfg)
    trainer = EmbodiedTrainer(model, device="cpu", lr=1e-3, max_grad_norm=1.0)

    for _ in range(20):
        batch = make_synthetic_transition_batch(cfg, batch_size=2, seq_len=8, device="cpu")
        stats = trainer.train_step(batch)
        assert stats["loss_finite"] is True
        assert stats["loss"] > 0.0

    assert trainer.global_step == 20


def test_embodied_training_checkpoint_resume(tmp_path) -> None:
    cfg = _tiny_cfg()
    model = EmbodiedModel(cfg)
    trainer = EmbodiedTrainer(model, device="cpu", lr=1e-3, max_grad_norm=1.0)

    for _ in range(3):
        trainer.train_step(make_synthetic_transition_batch(cfg, batch_size=2, seq_len=8, device="cpu"))

    ckpt_path = tmp_path / "embodied_train.pt"
    trainer.save_checkpoint(ckpt_path, extra_state={"phase": "offline"})

    model2 = EmbodiedModel(cfg)
    trainer2 = EmbodiedTrainer(model2, device="cpu", lr=1e-3, max_grad_norm=1.0)
    payload = trainer2.load_checkpoint(ckpt_path, strict=True)

    assert trainer2.global_step == 3
    assert payload.get("extra_state", {}).get("phase") == "offline"
    assert payload.get("optimizer_state_dict") is not None

    step4 = trainer2.train_step(make_synthetic_transition_batch(cfg, batch_size=2, seq_len=8, device="cpu"))
    assert step4["step"] == 4
