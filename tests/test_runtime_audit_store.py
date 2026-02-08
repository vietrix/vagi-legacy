from serve.runtime.audit import RuntimeAuditStore


def test_runtime_audit_store_append_list_and_clear() -> None:
    store = RuntimeAuditStore(max_records=4)
    store.append({"type": "core_step", "stateId": "s1", "riskMode": "safe"})
    store.append({"type": "core_plan", "stateId": "s1", "riskMode": "safe"})
    store.append({"type": "core_step", "stateId": "s2", "riskMode": "research"})
    store.append({"type": "core_plan", "stateId": "s3", "riskMode": "standard"})

    items = store.list()
    assert len(items) == 4
    assert items[0]["stateId"] == "s1"
    assert items[-1]["stateId"] == "s3"
    assert "timestamp" in items[0]

    tail = store.list(limit=1)
    assert len(tail) == 1
    assert tail[0]["stateId"] == "s3"
    replay = store.replay_lines(limit=2)
    assert len(replay) == 2
    assert replay[0].startswith("core_step")
    assert replay[1].startswith("core_plan")

    only_steps = store.list(event_type="core_step")
    assert len(only_steps) == 2
    only_s1 = store.list(state_id="s1")
    assert len(only_s1) == 2
    only_safe = store.list(risk_mode="safe")
    assert len(only_safe) == 2
    safe_plan_replay = store.replay_lines(event_type="core_plan", risk_mode="safe")
    assert len(safe_plan_replay) == 1
    assert safe_plan_replay[0].startswith("core_plan")

    deleted = store.clear()
    assert deleted == 4
    assert store.size() == 0
