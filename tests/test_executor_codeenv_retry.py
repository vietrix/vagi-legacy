from types import SimpleNamespace

import torch

from core.agi.executor import AGIExecutor
from core.base.memory import KVCache, RecurrentState


class _DummyModel:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(
            memory_consolidate_every=1000,
            episodic_sequence_length=2,
            action_dim=9,
            hidden_size=16,
            use_metacognition=False,
        )

    def init_state(self, batch_size: int, device: torch.device) -> RecurrentState:
        mem = torch.zeros((batch_size, 1), device=device)
        return RecurrentState(mem=mem, kv=KVCache.empty(1), timestep=0)

    def __call__(self, **kwargs):
        state = kwargs["state"]
        return {
            "action": torch.tensor([0], device=state.mem.device),
            "action_text": ["BAD_ACTION()", "RUN_TESTS()"],
            "state": state,
        }


class _DummyCodeEnv:
    def __init__(self) -> None:
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        if action != "RUN_TESTS()":
            raise ValueError("invalid action")
        return torch.zeros(8), 1.0, True, {"ok": True}


class _DummyToyEnv:
    def __init__(self) -> None:
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        assert isinstance(action, int)
        return torch.zeros(8), 0.0, True, {"ok": True}


def test_executor_codeenv_retry_and_transition_log() -> None:
    model = _DummyModel()
    env = _DummyCodeEnv()
    executor = AGIExecutor(model=model, max_steps=1, max_action_retries=2)

    history = executor.execute_episode(initial_obs=torch.zeros(8), env=env)
    assert len(history) == 1
    assert env.actions == ["RUN_TESTS()"]
    transition = history[0]
    assert transition["env_retry_count"] == 1
    assert transition["env_attempts"] == 2
    assert transition["env"]["done"] is True
    assert transition["env"]["action_text"] == "RUN_TESTS()"


def test_executor_non_code_env_uses_action_index() -> None:
    model = _DummyModel()
    env = _DummyToyEnv()
    executor = AGIExecutor(model=model, max_steps=1, max_action_retries=2)

    history = executor.execute_episode(initial_obs=torch.zeros(8), env=env)
    assert len(history) == 1
    assert env.actions == [0]
    assert history[0]["env"]["action_index"] == 0
