# Embodied v2 Migration Note

## Summary
- `core.embodied` is now the primary API for v2 world-model/embodied flows.
- `core.base` and `core.agi` are still available, but treated as legacy compatibility layers.

## New Primary API
- `EmbodiedConfig`
- `EmbodiedState`
- `EmbodiedModel`

## Main Methods
- `init_state(batch_size, device, cache_max_len)`
- `forward(batch)` for offline pretraining
- `step_env(obs, prev_action, state, action_mask=None)` for online interaction
- `plan(obs, state, planner_cfg)` for test-time planning (`cem` / `tree`)
- `prefill_text(input_ids, state=None)` and `step_text(input_ids, state)` for stateful decode

## Output Contract
- `lm_logits`
- `action_type_logits`
- `action_arg_logits`
- `value`
- `next_obs_pred`
- `reward_pred`
- `done_logit`
- `uncertainty`
- `state`

## Legacy Namespace
- `core.legacy.base.*` mirrors old `core.base.*`
- `core.legacy.agi.*` mirrors old `core.agi.*`

## Quick Migration Example
```python
import torch
from core.embodied import EmbodiedConfig, EmbodiedModel

cfg = EmbodiedConfig()
model = EmbodiedModel(cfg).eval()

obs = torch.randn(1, cfg.obs_dim)
state = model.init_state(batch_size=1, device=obs.device)

step = model.step_env(obs=obs, prev_action=torch.tensor([0]), state=state)
action = int(step["action_type"].item())
next_state = step["state"]
```

