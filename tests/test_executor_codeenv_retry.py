from types import SimpleNamespace

import torch

from core.agi.executor import AGIExecutor
from core.base.memory import KVCache, RecurrentState


class _DummyModel:
    def __init__(self, mode: str = "default") -> None:
        self.mode = mode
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
        if self.mode == "risky_patch":
            return {
                "action": torch.tensor([4], device=state.mem.device),
                "action_text": ['APPLY_PATCH("src/buggy.py", "return a - b\\n---\\nreturn a + b")'],
                "confidence": torch.tensor([[0.2]], device=state.mem.device),
                "uncertainty": torch.tensor([[2.0]], device=state.mem.device),
                "state": state,
            }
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


class _DummyCodeEnvRisk:
    def __init__(self) -> None:
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        if action not in {"PLAN_VERIFY()", "RUN_TESTS()"}:
            raise ValueError("invalid action")
        return torch.zeros(8), 0.5, True, {"ok": True}


class _AlwaysFailCodeEnv:
    def __init__(self) -> None:
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        raise RuntimeError("env down")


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
    assert transition["env_retry_count"] == 0
    assert transition["env_attempts"] == 1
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


def test_executor_safe_mode_blocks_risky_patch_and_logs_audit() -> None:
    model = _DummyModel(mode="risky_patch")
    env = _DummyCodeEnvRisk()
    executor = AGIExecutor(model=model, max_steps=1, max_action_retries=1, risk_mode="safe")

    history = executor.execute_episode(initial_obs=torch.zeros(8), env=env)
    assert len(history) == 1
    assert env.actions[0] == "PLAN_VERIFY()"
    assert history[0]["guardrail"]["blocked"] is True
    assert "risk_gate" in history[0]["guardrail"]["reasons"]

    audit = executor.get_audit_log(limit=1)
    assert len(audit) == 1
    assert audit[0]["guardrail_blocked"] is True
    replay = executor.replay_audit(limit=1)
    assert len(replay) == 1
    assert "blocked=True" in replay[0]


def test_executor_circuit_breaker_and_audit_export(tmp_path) -> None:
    model = _DummyModel()
    env = _AlwaysFailCodeEnv()
    executor = AGIExecutor(
        model=model,
        max_steps=5,
        max_action_retries=0,
        max_consecutive_env_errors=2,
    )

    history = executor.execute_episode(initial_obs=torch.zeros(8), env=env)
    assert len(history) == 2
    assert history[-1]["circuit_breaker"] is True
    assert history[-1]["stop_reason"] == "max_consecutive_env_errors"

    stats = executor.get_statistics()
    assert stats["env_errors"] >= 2
    assert stats["circuit_breaker_trips"] >= 1

    out_path = tmp_path / "audit.json"
    executor.export_audit_json(out_path)
    assert out_path.exists()
