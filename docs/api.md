# API

Public entry points:
- `EmbodiedConfig`
- `EmbodiedState`
- `TransitionBatch`
- `ActionBatch`
- `EmbodiedModel`
  - `init_state(batch_size, device, cache_max_len)`
  - `forward(batch)`
  - `step_env(obs, prev_action, state, action_mask=None)`
  - `plan(obs, state, planner_cfg)`
  - `prefill_text(input_ids, state=None)`
  - `step_text(input_ids, state)`

Legacy compatibility (deprecation bridge):
- `core.base.*`
- `core.agi.*`

