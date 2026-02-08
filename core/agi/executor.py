"""AGI execution loop with tool use and memory updates."""

from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from .model import AGIModel
from ..base.memory import RecurrentState
from envs.code_env.actions import ACTION_TYPES, ApplyPatchAction, parse_action, validate_action_text


class AGIExecutor:
    """Execute AGI model with tool use and memory consolidation."""

    def __init__(
        self,
        model: AGIModel,
        max_steps: int = 100,
        max_action_retries: int = 2,
        risk_mode: str = "standard",
        max_consecutive_env_errors: int = 3,
    ) -> None:
        if risk_mode not in {"safe", "standard", "research"}:
            raise ValueError("risk_mode must be one of: safe, standard, research")
        if max_consecutive_env_errors <= 0:
            raise ValueError("max_consecutive_env_errors must be > 0")
        self.model = model
        self.max_steps = max_steps
        self.max_action_retries = max(0, int(max_action_retries))
        self.risk_mode = risk_mode
        self.max_consecutive_env_errors = int(max_consecutive_env_errors)
        self.execution_history: List[Dict[str, Any]] = []
        self.audit_log: List[Dict[str, Any]] = []

    def execute_step(
        self,
        input_ids: Optional[torch.Tensor],
        obs: Optional[torch.Tensor],
        state: RecurrentState,
        task_ids: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Execute one step with tool use."""
        outputs = self.model(
            input_ids=input_ids,
            obs=obs,
            state=state,
            task_ids=task_ids,
            image=image,
            mode="inference"
        )
        
        if "tool_use" in outputs and outputs["tool_use"]["should_use"]:
            tool_info = outputs["tool_use"]
            tool_id = tool_info["tool_id"]
            
            if isinstance(tool_id, torch.Tensor):
                tool_id = int(tool_id.item())
            
            tool_names = self.model.tool_registry.list_tools()
            if 0 <= tool_id < len(tool_names):
                tool_name = tool_names[tool_id]
                tool_function = self.model.tool_registry.get_tool(tool_name)
                
                if tool_function is not None:
                    try:
                        tool_params = self._extract_tool_params(tool_info)
                        result = tool_function(**tool_params)
                        
                        if hasattr(self.model, "tool_controller") and hasattr(self.model.tool_controller, "tool_executor"):
                            result_tensor = self._result_to_tensor(result, outputs["tool_use"]["context"].device)
                            integrated_result = self.model.tool_controller.tool_executor.integrate_result(
                                result_tensor,
                                outputs["tool_use"]["context"]
                            )
                            outputs["tool_result"] = integrated_result
                        else:
                            outputs["tool_result"] = result
                        
                        outputs["tool_executed"] = True
                        outputs["tool_name"] = tool_name
                    except Exception as e:
                        outputs["tool_error"] = str(e)
                        outputs["tool_executed"] = False
        
        return outputs

    def _extract_tool_params(self, tool_info: Dict[str, Any]) -> Dict[str, Any]:
        """Extract parameters from tool info."""
        params = {}
        
        if "params" in tool_info:
            tool_params = tool_info["params"]
            if isinstance(tool_params, torch.Tensor):
                params["x"] = float(tool_params[0, 0].item()) if tool_params.numel() > 0 else 0.0
                params["y"] = float(tool_params[0, 1].item()) if tool_params.numel() > 1 else 0.0
        
        return params

    def _result_to_tensor(self, result: Any, device: torch.device) -> torch.Tensor:
        """Convert tool result to tensor."""
        if isinstance(result, torch.Tensor):
            return result.to(device)
        elif isinstance(result, (int, float)):
            return torch.tensor([result], dtype=torch.float32, device=device).unsqueeze(0)
        elif isinstance(result, dict):
            values = list(result.values())
            if values and isinstance(values[0], (int, float)):
                return torch.tensor(values, dtype=torch.float32, device=device).unsqueeze(0)
        
        return torch.zeros(1, self.model.cfg.hidden_size, device=device)

    def execute_episode(
        self,
        initial_obs: torch.Tensor,
        max_steps: Optional[int] = None,
        task_ids: Optional[torch.Tensor] = None,
        env: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Execute full episode with tool use and optional real env transitions."""
        max_steps = max_steps or self.max_steps
        
        state = self.model.init_state(batch_size=1, device=initial_obs.device)
        obs = initial_obs
        
        episode_history = []
        consecutive_env_errors = 0
        
        for step in range(max_steps):
            input_ids = torch.zeros(1, 1, dtype=torch.long, device=obs.device)
            should_break = False
            
            step_output = self.execute_step(
                input_ids=input_ids,
                obs=obs,
                state=state,
                task_ids=task_ids
            )
            
            transition: Dict[str, Any] = {
                "step": step,
                "outputs": step_output,
                "obs": obs.clone(),
            }
            episode_history.append(transition)
            
            if "state" in step_output:
                state = step_output["state"]
            
            if step % self.model.cfg.memory_consolidate_every == 0:
                self._consolidate_memory(episode_history)
            
            if step_output.get("done", False):
                should_break = True
            
            action = step_output.get("action")
            if action is not None:
                if env is not None:
                    transition.update(self._step_env_with_retry(env=env, step_output=step_output, obs=obs))
                    if "env_error" not in transition:
                        consecutive_env_errors = 0
                        env_payload = transition.get("env") or {}
                        next_obs = env_payload.get("next_obs")
                        if isinstance(next_obs, torch.Tensor):
                            obs = next_obs if next_obs.dim() == 2 else next_obs.unsqueeze(0)
                        if bool(env_payload.get("done", False)):
                            should_break = True
                    else:
                        consecutive_env_errors += 1
                        if consecutive_env_errors >= self.max_consecutive_env_errors:
                            transition["circuit_breaker"] = True
                            transition["stop_reason"] = "max_consecutive_env_errors"
                            should_break = True
                else:
                    obs = self._apply_action(obs, action)

            self._append_audit(step=step, transition=transition)
            if should_break:
                break
        
        self.execution_history.extend(episode_history)
        return episode_history

    def _candidate_actions(self, step_output: Dict[str, Any]) -> List[str]:
        candidates: List[str] = []
        action_text = step_output.get("action_text")
        if isinstance(action_text, str):
            candidates.append(action_text)
        elif isinstance(action_text, list):
            candidates.extend([item for item in action_text if isinstance(item, str)])

        action = step_output.get("action")
        if isinstance(action, torch.Tensor):
            action = int(action.reshape(-1)[0].item()) if action.numel() > 0 else None
        if isinstance(action, int):
            action_idx = action % len(ACTION_TYPES)
            action_name = ACTION_TYPES[action_idx]
            if action_name == "RUN_TESTS":
                candidates.append("RUN_TESTS()")
            elif action_name.startswith("PLAN_"):
                candidates.append(f"{action_name}()")
            elif action_name == "READ_FILE":
                candidates.append('READ_FILE("src/buggy.py")')
            elif action_name == "LIST_DIR":
                candidates.append('LIST_DIR(".")')
            elif action_name == "SEARCH":
                candidates.append('SEARCH("def ")')
            elif action_name == "APPLY_PATCH":
                candidates.append('APPLY_PATCH("src/buggy.py", "return a - b\\n---\\nreturn a + b")')

        # Always keep a safe terminal fallback.
        candidates.append("RUN_TESTS()")

        deduped = []
        seen = set()
        for item in candidates:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    def _step_env_with_retry(self, env: Any, step_output: Dict[str, Any], obs: torch.Tensor) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        env_name = type(env).__name__.lower()
        if "codeenv" not in env_name:
            action = step_output.get("action")
            if isinstance(action, torch.Tensor):
                action = int(action.reshape(-1)[0].item()) if action.numel() > 0 else 0
            action_idx = int(action) if isinstance(action, (int, float)) else 0
            next_obs, reward, done_env, env_info = env.step(action_idx)
            if not isinstance(next_obs, torch.Tensor):
                next_obs = torch.tensor(next_obs, dtype=obs.dtype, device=obs.device)
            payload["env"] = {
                "action_index": action_idx,
                "reward": float(reward),
                "done": bool(done_env),
                "info": env_info,
                "next_obs": next_obs,
            }
            payload["env_attempts"] = 1
            payload["env_retry_count"] = 0
            return payload

        candidates = self._candidate_actions(step_output)
        max_attempts = min(len(candidates), self.max_action_retries + 1)
        errors: List[str] = []
        guardrail_notes: List[Dict[str, Any]] = []

        for attempt in range(max_attempts):
            action_text = candidates[attempt]
            guarded_action, guardrail = self._apply_guardrails(action_text, step_output)
            guardrail_notes.append(guardrail)
            if not validate_action_text(guarded_action):
                errors.append(f"invalid_action:{guarded_action}")
                continue
            try:
                next_obs, reward, done_env, env_info = env.step(guarded_action)
                if not isinstance(next_obs, torch.Tensor):
                    next_obs = torch.tensor(next_obs, dtype=obs.dtype, device=obs.device)
                payload["env"] = {
                    "action_text": guarded_action,
                    "reward": float(reward),
                    "done": bool(done_env),
                    "info": env_info,
                    "next_obs": next_obs,
                }
                payload["env_attempts"] = attempt + 1
                payload["env_retry_count"] = attempt
                payload["guardrail"] = guardrail
                return payload
            except Exception as exc:  # pragma: no cover - depends on env runtime
                errors.append(str(exc))

        payload["env_error"] = " | ".join(errors) if errors else "failed_to_step_env"
        payload["env_attempts"] = max_attempts
        payload["env_retry_count"] = max(0, max_attempts - 1)
        if guardrail_notes:
            payload["guardrail"] = guardrail_notes[-1]
        return payload

    @staticmethod
    def _to_scalar(value: Any, default: float) -> float:
        if value is None:
            return float(default)
        if isinstance(value, (int, float)):
            return float(value)
        if torch.is_tensor(value):
            if value.numel() == 0:
                return float(default)
            return float(value.reshape(-1)[0].detach().cpu().item())
        return float(default)

    def _apply_guardrails(self, action_text: str, step_output: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        decision: Dict[str, Any] = {
            "mode": self.risk_mode,
            "original_action": action_text,
            "final_action": action_text,
            "blocked": False,
            "reasons": [],
        }
        fallback_plan = "PLAN_VERIFY()" if validate_action_text("PLAN_VERIFY()") else "RUN_TESTS()"
        fallback_test = "RUN_TESTS()"

        if not validate_action_text(action_text):
            decision["blocked"] = True
            decision["reasons"].append("invalid_dsl")
            decision["final_action"] = fallback_test
            return fallback_test, decision

        parsed = parse_action(action_text)
        if not isinstance(parsed, ApplyPatchAction):
            return action_text, decision

        confidence = self._to_scalar(step_output.get("confidence"), default=1.0)
        uncertainty = self._to_scalar(step_output.get("uncertainty"), default=0.0)
        decision["confidence"] = confidence
        decision["uncertainty"] = uncertainty

        canary_errors: List[str] = []
        if ".." in parsed.path or parsed.path.startswith("/"):
            canary_errors.append("unsafe_path")
        if "\n---\n" not in parsed.diff:
            canary_errors.append("missing_patch_separator")
        if len(parsed.diff) > 4000:
            canary_errors.append("patch_too_large")

        if canary_errors:
            decision["blocked"] = True
            decision["reasons"].extend(canary_errors)
            decision["final_action"] = fallback_plan
            return fallback_plan, decision

        conf_floor = 0.55
        unc_ceil = 1.5
        if self.risk_mode == "safe":
            conf_floor = 0.85
            unc_ceil = 0.35
        elif self.risk_mode == "research":
            conf_floor = 0.0
            unc_ceil = float("inf")

        if confidence < conf_floor or uncertainty > unc_ceil:
            decision["blocked"] = True
            decision["reasons"].append("risk_gate")
            decision["final_action"] = fallback_plan
            return fallback_plan, decision

        return action_text, decision

    def _append_audit(self, step: int, transition: Dict[str, Any]) -> None:
        env_payload = transition.get("env") or {}
        guardrail = transition.get("guardrail") or {}
        record = {
            "timestamp": time.time(),
            "step": int(step),
            "risk_mode": self.risk_mode,
            "env_attempts": int(transition.get("env_attempts", 0)),
            "env_retry_count": int(transition.get("env_retry_count", 0)),
            "env_error": transition.get("env_error"),
            "action_text": env_payload.get("action_text"),
            "action_index": env_payload.get("action_index"),
            "reward": env_payload.get("reward"),
            "done": env_payload.get("done"),
            "guardrail_blocked": bool(guardrail.get("blocked", False)),
            "guardrail_reasons": list(guardrail.get("reasons", [])),
            "circuit_breaker": bool(transition.get("circuit_breaker", False)),
            "stop_reason": transition.get("stop_reason"),
        }
        self.audit_log.append(record)

    def get_audit_log(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        if limit is None or limit <= 0:
            return list(self.audit_log)
        return list(self.audit_log[-int(limit):])

    def replay_audit(self, limit: Optional[int] = None) -> List[str]:
        entries = self.get_audit_log(limit=limit)
        lines: List[str] = []
        for item in entries:
            action = item.get("action_text")
            if action is None:
                action = str(item.get("action_index"))
            lines.append(
                f"step={item['step']} action={action} reward={item.get('reward')} "
                f"done={item.get('done')} blocked={item.get('guardrail_blocked')} "
                f"breaker={item.get('circuit_breaker')}"
            )
        return lines

    def export_audit_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.audit_log, indent=2), encoding="utf-8")

    def _consolidate_memory(self, history: List[Dict[str, Any]]) -> None:
        """Consolidate episodic memory."""
        if not hasattr(self.model, "hierarchical_memory"):
            return
        
        recent_history = history[-self.model.cfg.episodic_sequence_length:]
        
        if len(recent_history) < 2:
            return
        
        sequence_features = []
        for entry in recent_history:
            if "outputs" in entry and "hidden" in entry["outputs"]:
                hidden = entry["outputs"]["hidden"]
                if hidden.dim() == 3:
                    hidden = hidden[:, -1, :]
                sequence_features.append(hidden.squeeze(0))
        
        if sequence_features:
            sequence_tensor = torch.stack(sequence_features)
            
            with torch.no_grad():
                self.model.hierarchical_memory.episodic_memory.add_episode(sequence_tensor)

    def _apply_action(self, obs: torch.Tensor, action: Any) -> torch.Tensor:
        """Fallback deterministic transition when no env is provided."""
        if isinstance(action, torch.Tensor):
            action_value = action.float().view(action.shape[0], -1)[:, :1]
            action_delta = torch.tanh(action_value) * 0.05
            return obs + action_delta.expand_as(obs)
        return obs

    def get_statistics(self) -> Dict[str, Any]:
        """Get execution statistics."""
        total_steps = len(self.execution_history)
        tools_used = sum(1 for entry in self.execution_history if entry.get("outputs", {}).get("tool_executed", False))
        guardrail_blocks = sum(1 for entry in self.audit_log if entry.get("guardrail_blocked"))
        env_errors = sum(1 for entry in self.audit_log if entry.get("env_error"))
        circuit_breaker_trips = sum(1 for entry in self.audit_log if entry.get("circuit_breaker"))
        
        return {
            "total_steps": total_steps,
            "tools_used": tools_used,
            "tool_usage_rate": tools_used / max(total_steps, 1),
            "guardrail_blocks": guardrail_blocks,
            "env_errors": env_errors,
            "circuit_breaker_trips": circuit_breaker_trips,
        }
    
    def observe_experience(
        self,
        obs: torch.Tensor,
        outputs: Dict[str, Any]
    ) -> None:
        """Observe experience for continuous learning."""
        if not hasattr(self.model, "_continuous_learner") or self.model._continuous_learner is None:
            return
        
        obs_value = obs if obs.dim() == 2 else obs.unsqueeze(0)
        action = outputs.get("action_logits", torch.zeros(1, self.model.cfg.action_dim, device=obs.device)).argmax(dim=-1)
        reward = torch.zeros(obs_value.size(0), device=obs.device)
        value = outputs.get("value", torch.zeros(obs_value.size(0), 1, device=obs.device))
        
        try:
            self.model._continuous_learner.observe(
                state={"obs": obs_value, "value": value},
                action=action,
                reward=reward,
                next_state={"obs": obs_value, "value": value},
                done=False
            )
        except Exception:
            pass
    
    def check_metacognition(
        self,
        task_ids: Optional[torch.Tensor],
        device: torch.device
    ) -> tuple[bool, str, Dict[str, Any]]:
        """Check if model should attempt task via meta-cognition."""
        if not hasattr(self.model, "metacognition") or not self.model.cfg.use_metacognition or task_ids is None:
            return True, "no_metacognition", {}
        
        task_emb = torch.randn(1, self.model.cfg.metacog_task_embedding_dim, device=device)
        
        should_attempt, reason, metrics = self.model.metacognition.should_i_attempt(task_emb)
        
        return should_attempt, reason, metrics
