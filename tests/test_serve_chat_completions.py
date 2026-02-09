import pytest

fastapi = pytest.importorskip("fastapi")
testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient

from serve.app.main import createApp


def test_chat_completions_non_streaming_contract() -> None:
    app = createApp()
    client = TestClient(app)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "vAGI-foundation-v1",
            "messages": [
                {"role": "system", "content": "You are vAGI."},
                {"role": "user", "content": "Say hello"},
            ],
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["model"] == "vAGI-foundation-v1"
    assert isinstance(payload["choices"], list) and len(payload["choices"]) == 1
    assert payload["choices"][0]["message"]["role"] == "assistant"
    assert "usage" in payload


def test_chat_completions_stream_not_supported_yet() -> None:
    app = createApp()
    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )
    assert response.status_code == 400
    payload = response.json()
    assert "error" in payload
