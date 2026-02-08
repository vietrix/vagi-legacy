import torch

from core.interaction.tools import ToolRegistry, ToolSelector, ToolUseController


def test_tool_selector_any_hidden_size() -> None:
    selector = ToolSelector(hidden_size=32, num_tools=5)
    context = torch.randn(4, 123)
    selected, probs = selector(context, available_tools=[0, 2, 4])
    assert selected.shape == (4,)
    assert probs.shape == (4, 5)


def test_tool_use_controller_batched_no_item_crash() -> None:
    registry = ToolRegistry()
    registry.register("add", lambda x=0.0, y=0.0: x + y, "add numbers")
    registry.register("mul", lambda x=1.0, y=1.0: x * y, "multiply numbers")

    controller = ToolUseController(hidden_size=32, num_tools=2, tool_registry=registry)
    context = torch.randn(3, 32)
    should_use, tool_id, params = controller(context, threshold=0.0)

    assert isinstance(should_use, bool)
    if should_use:
        assert isinstance(tool_id, int)
        assert params is not None

