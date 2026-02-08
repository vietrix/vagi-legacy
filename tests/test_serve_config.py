from serve.app.config import load_config


def test_serve_config_risk_mode_env(monkeypatch) -> None:
    monkeypatch.setenv("VAGI_RISK_MODE", "safe")
    monkeypatch.setenv("VAGI_MAX_CONSECUTIVE_ENV_ERRORS", "7")
    cfg = load_config()
    assert cfg.risk_mode == "safe"
    assert cfg.max_consecutive_env_errors == 7


def test_serve_config_risk_mode_invalid_fallback(monkeypatch) -> None:
    monkeypatch.setenv("VAGI_RISK_MODE", "invalid_mode")
    cfg = load_config()
    assert cfg.risk_mode == "standard"
