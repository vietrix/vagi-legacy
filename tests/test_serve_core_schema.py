import torch

from serve.schemas.core import outputs_to_payload


def test_outputs_to_payload_embodied_mapping() -> None:
    outputs = {
        "lm_logits": torch.randn(1, 2, 4),
        "action_type_logits": torch.randn(1, 6),
        "action_arg_logits": torch.randn(1, 8, 16),
        "action_type": torch.tensor([3]),
        "action_text": ["RUN_TESTS()"],
        "action_valid": torch.tensor([1.0]),
        "value": torch.randn(1, 1),
        "next_obs_pred": torch.randn(1, 16),
        "reward_pred": torch.randn(1, 1),
        "done_logit": torch.randn(1, 1),
        "uncertainty": torch.randn(1, 1),
    }
    payload = outputs_to_payload(outputs)
    assert payload["lmLogits"] is not None
    assert payload["textLogits"] is not None
    assert payload["actionTypeLogits"] is not None
    assert payload["actionArgLogits"] is not None
    assert payload["nextObsPred"] is not None
    assert payload["rewardPred"] is not None
    assert payload["doneLogit"] is not None
