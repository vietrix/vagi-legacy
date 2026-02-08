import torch

from core.architecture.config import MLAConfig, MoEConfig, VAGIv2Config
from core.embodied import EmbodiedConfig, EmbodiedModel, EmbodiedState, TransitionBatch
from envs.code_env.actions import parse_action


def _make_cfg() -> EmbodiedConfig:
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
    )
    return EmbodiedConfig(
        v2=v2,
        obs_dim=16,
        action_type_dim=9,
        action_arg_vocab=64,
        action_arg_length=16,
        memory_slots=4,
        dropout=0.0,
        uncertainty_samples=2,
    )


def _make_model() -> EmbodiedModel:
    torch.manual_seed(0)
    model = EmbodiedModel(_make_cfg())
    model.eval()
    return model


def test_embodied_step_cache_parity() -> None:
    model = _make_model()
    input_ids = torch.randint(0, model.cfg.v2.vocab_size, (1, 6), dtype=torch.long)
    obs = torch.zeros(1, model.cfg.obs_dim)

    full = model.forward(TransitionBatch(input_ids=input_ids, obs=obs))
    prefill = model.prefill_text(input_ids)

    assert torch.allclose(prefill["lm_logits"], full["lm_logits"], atol=1e-5, rtol=1e-5)


def test_eval_determinism() -> None:
    model = _make_model()
    obs = torch.randn(1, model.cfg.obs_dim)
    prev = torch.tensor([1], dtype=torch.long)
    state = model.init_state(batch_size=1, device=obs.device)

    out_a = model.step_env(obs, prev, state.clone())
    out_b = model.step_env(obs, prev, state.clone())

    assert torch.allclose(out_a["action_type_logits"], out_b["action_type_logits"], atol=1e-6)
    assert torch.allclose(out_a["uncertainty"], out_b["uncertainty"], atol=1e-6)
    assert torch.allclose(out_a["state"].memory_slots, out_b["state"].memory_slots, atol=1e-6)


def test_planner_action_validity_all_depths() -> None:
    model = _make_model()
    obs = torch.randn(1, model.cfg.obs_dim)
    state = model.init_state(batch_size=1, device=obs.device)
    mask = torch.zeros((1, model.cfg.action_type_dim), dtype=torch.float32)
    mask[:, 2] = 1.0

    out = model.plan(
        obs,
        state,
        planner_cfg={
            "strategy": "cem",
            "horizon": 3,
            "num_candidates": 6,
            "cem_iters": 2,
            "elite_frac": 0.5,
            "action_mask": mask,
        },
    )

    assert int(out["action"].item()) == 2
    assert (out["candidate_actions"] == 2).all()


def test_codeenv_action_dsl_valid() -> None:
    model = _make_model()
    obs = torch.randn(2, model.cfg.obs_dim)
    prev = torch.tensor([1, 2], dtype=torch.long)
    state = model.init_state(batch_size=2, device=obs.device)
    out = model.step_env(obs, prev, state, env_name="codeenv")

    assert out["action_valid"].all().item() is True
    for text in out["action_text"]:
        parsed = parse_action(text)
        assert parsed is not None


def test_planner_budget_and_ood_stop() -> None:
    model = _make_model()
    obs = torch.randn(1, model.cfg.obs_dim)
    state = model.init_state(batch_size=1, device=obs.device)
    mask = torch.zeros((1, model.cfg.action_type_dim), dtype=torch.float32)
    mask[:, 1] = 1.0

    out = model.plan(
        obs,
        state,
        planner_cfg={
            "strategy": "cem",
            "horizon": 4,
            "num_candidates": 8,
            "action_mask": mask,
            "action_validity_threshold": 0.5,
            "ood_uncertainty_threshold": 0.0,
            "ood_policy": "stop",
        },
    )

    assert out["budget"] is not None
    assert out["budget"]["horizon"] == 1
    assert out["budget"]["num_candidates"] == 1
    assert out["early_stop"] is True
    assert out["stopReason"] == "ood_uncertainty"


def test_checkpoint_roundtrip_v2(tmp_path) -> None:
    model = _make_model()
    obs = torch.randn(1, model.cfg.obs_dim)
    state = model.init_state(batch_size=1, device=obs.device)
    warm = model.step_env(obs, torch.tensor([1]), state)
    state_after = warm["state"]

    payload = {
        "model": model.state_dict(),
        "state": state_after.as_dict(),
    }
    ckpt_path = tmp_path / "embodied_v2.pt"
    torch.save(payload, ckpt_path)

    model2 = _make_model()
    loaded = torch.load(ckpt_path, map_location=obs.device)
    model2.load_state_dict(loaded["model"], strict=True)
    state2 = EmbodiedState.from_dict(loaded["state"])

    out_a = model.step_env(obs, torch.tensor([3]), state_after.clone())
    out_b = model2.step_env(obs, torch.tensor([3]), state2.clone())
    assert torch.allclose(out_a["action_type_logits"], out_b["action_type_logits"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_a["value"], out_b["value"], atol=1e-6, rtol=1e-6)

