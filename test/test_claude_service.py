import sys
import types

import claude_service


def test_missing_api_key_does_not_call_anthropic(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert claude_service.ask_claude("Hello") == "Claude API key is not configured."


def test_claude_returns_text_and_includes_history(monkeypatch):
    captured = {}

    class FakeMessages:
        def create(self, **kwargs):
            captured.update(kwargs)
            text_block = types.SimpleNamespace(type="text", text="Hello from Claude")
            return types.SimpleNamespace(content=[text_block])

    class FakeAnthropic:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.messages = FakeMessages()

    fake_module = types.ModuleType("anthropic")
    fake_module.Anthropic = FakeAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)

    result = claude_service.ask_claude(
        "What is 2 + 2?",
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        api_key="test-key",
    )

    assert result == "Hello from Claude"
    assert captured["api_key"] == "test-key"
    assert captured["messages"][-1] == {"role": "user", "content": "What is 2 + 2?"}
    assert captured["messages"][:-1] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]
