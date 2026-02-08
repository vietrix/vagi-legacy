import torch

from serve.app.config import ServeConfig
from serve.runtime.adapters.core import CoreAdapter


def _make_adapter() -> CoreAdapter:
    cfg = ServeConfig(
        hidden_size=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=128,
        max_seq_len=128,
        obs_dim=16,
        action_dim=6,
        memory_slots=4,
        dropout=0.0,
        use_uncertainty=False,
    )
    return CoreAdapter(cfg.build_model_config(), device="cpu")


def test_runtime_adapter_embodied_contract() -> None:
    adapter = _make_adapter()
    state = adapter.init_state(batch_size=1)
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    obs = torch.randn(1, 16)
    out = adapter.step(input_ids=input_ids, obs=obs, state=state)

    required = {
        "lm_logits",
        "action_type_logits",
        "action_arg_logits",
        "value",
        "next_obs_pred",
        "reward_pred",
        "done_logit",
        "uncertainty",
        "state",
    }
    assert required.issubset(out.keys())
    assert out["state"].timestep >= 1


def test_runtime_adapter_plan_respects_action_mask() -> None:
    adapter = _make_adapter()
    state = adapter.init_state(batch_size=1)
    input_ids = torch.tensor([[1]], dtype=torch.long)
    obs = torch.randn(1, 16)
    action_mask = torch.zeros((1, 6), dtype=torch.float32)
    action_mask[:, 2] = 1.0

    out = adapter.plan(
        input_ids=input_ids,
        obs=obs,
        state=state,
        task_ids=None,
        num_candidates=8,
        horizon=3,
        uncertainty_weight=1.0,
        info_gain_weight=0.0,
        strategy="cem",
        action_mask=action_mask,
        random_seed=0,
    )
    assert int(out["action"].item()) == 2
