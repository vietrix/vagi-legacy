from serve.runtime.audit import RuntimeAuditStore


def test_runtime_audit_store_append_list_and_clear() -> None:
    store = RuntimeAuditStore(max_records=2)
    store.append({"type": "core_step", "stateId": "s1"})
    store.append({"type": "core_plan", "stateId": "s1"})
    store.append({"type": "core_step", "stateId": "s2"})

    items = store.list()
    assert len(items) == 2
    assert items[0]["stateId"] == "s1"
    assert items[1]["stateId"] == "s2"
    assert "timestamp" in items[0]

    tail = store.list(limit=1)
    assert len(tail) == 1
    assert tail[0]["stateId"] == "s2"
    replay = store.replay_lines(limit=2)
    assert len(replay) == 2
    assert replay[0].startswith("core_plan")
    assert replay[1].startswith("core_step")

    deleted = store.clear()
    assert deleted == 2
    assert store.size() == 0
