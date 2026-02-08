import importlib
import warnings


def test_backward_legacy_imports() -> None:
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        base_mod = importlib.reload(importlib.import_module("core.base"))
        agi_mod = importlib.reload(importlib.import_module("core.agi"))
        legacy_base_model = importlib.import_module("core.legacy.base.model")
        legacy_agi_model = importlib.import_module("core.legacy.agi.model")

    assert hasattr(base_mod, "VAGICore")
    assert hasattr(agi_mod, "AGIModel")
    assert hasattr(legacy_base_model, "VAGICore")
    assert hasattr(legacy_agi_model, "AGIModel")
    assert any("legacy" in str(item.message).lower() for item in records)

