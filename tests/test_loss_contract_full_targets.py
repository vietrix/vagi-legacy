import torch

from core.agi.config import load_agi_tiny_config
from core.agi.model import AGIModel


def test_loss_contract_full_targets() -> None:
    cfg = load_agi_tiny_config()
    cfg.use_world_pred = True
    cfg.world_model_horizon = 1
    cfg.use_intrinsic_motivation = True
    cfg.use_metacognition = True
    cfg.use_language_modeling = True
    cfg.use_masked_lm = False

    model = AGIModel(cfg).eval()
    bsz, seq_len = 1, 8

    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len), dtype=torch.long)
    labels = input_ids.clone()
    obs = torch.randn(bsz, cfg.obs_dim)
    state = model.init_state(batch_size=bsz, device=obs.device)

    targets = {
        "actions": torch.randint(0, cfg.action_dim, (bsz,), dtype=torch.long),
        "values": torch.randn(bsz, 1),
        "actual_rewards": torch.zeros(bsz, 1),
        "actual_success": torch.ones(bsz, 1),
    }

    outputs = model(
        input_ids=input_ids,
        obs=obs,
        state=state,
        labels=labels,
        targets=targets,
        mode="inference",
        return_loss=True,
    )

    assert "losses_breakdown" in outputs
    assert "language" in outputs["losses_breakdown"]
    # Main contract check: no runtime TypeError in intrinsic/meta branches.
    assert outputs.get("loss") is None or torch.is_tensor(outputs["loss"])

