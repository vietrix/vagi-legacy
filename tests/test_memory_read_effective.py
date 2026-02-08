import torch

from core.base import VAGIConfig, VAGICore


def test_memory_is_read_effective() -> None:
    cfg = VAGIConfig(
        vocab_size=64,
        hidden_size=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=4,
        mlp_ratio=2.0,
        max_seq_len=8,
        obs_dim=8,
        obs_tokens=1,
        action_dim=4,
        memory_slots=2,
        dropout=0.0,
        use_world_pred=False,
    )
    model = VAGICore(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 3), dtype=torch.long)
    obs = torch.randn(1, cfg.obs_dim)

    state_a = model.init_state(1)
    state_b = state_a.clone()
    state_b.mem.fill_(1.0)

    out_a = model.forward(input_ids=input_ids, obs=obs, state=state_a)
    out_b = model.forward(input_ids=input_ids, obs=obs, state=state_b)

    assert not torch.allclose(out_a["action_logits"], out_b["action_logits"])

