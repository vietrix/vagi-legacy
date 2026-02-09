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


def test_runtime_audit_store_cursor_pagination_order() -> None:
    store = RuntimeAuditStore(max_records=10)
    for idx in range(5):
        store.append({"type": "core_step", "stateId": f"s{idx}", "riskMode": "standard", "idx": idx})

    page_desc, next_desc, total_desc = store.paginate(limit=2, order="desc")
    assert total_desc == 5
    assert len(page_desc) == 2
    assert page_desc[0]["stateId"] == "s4"
    assert page_desc[1]["stateId"] == "s3"
    assert next_desc == "2"

    page_desc_2, next_desc_2, _ = store.paginate(limit=2, order="desc", cursor=next_desc)
    assert [item["stateId"] for item in page_desc_2] == ["s2", "s1"]
    assert next_desc_2 == "4"

    page_asc, next_asc, total_asc = store.paginate(limit=3, order="asc")
    assert total_asc == 5
    assert [item["stateId"] for item in page_asc] == ["s0", "s1", "s2"]
    assert next_asc == "3"

    replay_page, replay_next, replay_total = store.replay_page(limit=2, order="desc")
    assert replay_total == 5
    assert len(replay_page) == 2
    assert replay_page[0].startswith("core_step state=s4")
    assert replay_next == "2"


def test_runtime_audit_store_time_window_filters() -> None:
    store = RuntimeAuditStore(max_records=10)
    store.append({"type": "core_step", "stateId": "s1", "riskMode": "safe"})
    first_ts = store.list(limit=1)[0]["timestamp"]
    store.append({"type": "core_plan", "stateId": "s2", "riskMode": "safe"})
    second_ts = store.list(limit=1)[0]["timestamp"]
    store.append({"type": "core_step", "stateId": "s3", "riskMode": "research"})

    window_a = store.list(since=first_ts, until=second_ts)
    assert len(window_a) >= 2
    only_recent = store.list(since=second_ts)
    assert len(only_recent) >= 2
    replay_recent = store.replay_lines(since=second_ts)
    assert len(replay_recent) >= 2


def test_runtime_audit_store_chat_completion_line_format() -> None:
    store = RuntimeAuditStore(max_records=10)
    store.append(
        {
            "type": "chat_completion",
            "requestId": "chatcmpl-123",
            "authenticMode": "strict",
            "branch": "answer_with_citation",
            "abstained": False,
            "abstainReason": "",
            "confidence": 0.82,
            "uncertainty": 0.18,
            "evidenceScore": 0.73,
            "citationIds": ["a", "b"],
        }
    )
    lines = store.replay_lines(limit=1)
    assert len(lines) == 1
    assert "chat_completion" in lines[0]
    assert "citations=2" in lines[0]
    assert "evidence_score=0.73" in lines[0]
