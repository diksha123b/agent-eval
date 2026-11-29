"""MockProvider: scripted turns, request recording and exhaustion."""

import pytest

from agent_eval.providers import MockProvider, ModelTurn, Provider, ProviderError
from agent_eval.trajectory import Message, ToolCall


def test_satisfies_provider_protocol() -> None:
    provider = MockProvider([])
    assert isinstance(provider, Provider)
    assert provider.name == "mock"
    assert provider.model == "scripted"


def test_script_item_forms() -> None:
    turn = ModelTurn(text="hi", tool_calls=[ToolCall(id="x", name="get_order")])
    provider = MockProvider(
        [
            {"tool": "get_order", "args": {"order_id": "ORD-1"}},
            [{"tool": "get_order", "args": {"order_id": "ORD-1"}}, {"tool": "send_email"}],
            "All done.",
            turn,
        ]
    )
    first = provider.chat("sys", [], [])
    assert first.text == ""
    assert first.tool_calls == [
        ToolCall(id="call_1", name="get_order", arguments={"order_id": "ORD-1"})
    ]
    second = provider.chat("sys", [], [])
    assert [c.id for c in second.tool_calls] == ["call_2", "call_3"]
    assert second.tool_calls[1].arguments == {}
    assert provider.chat("sys", [], []) == ModelTurn(text="All done.")
    assert provider.chat("sys", [], []) is turn
    assert provider.remaining == 0


def test_exhausted_script_raises_provider_error() -> None:
    provider = MockProvider(["only one"])
    provider.chat("sys", [], [])
    with pytest.raises(ProviderError, match="exhausted after 1 turns"):
        provider.chat("sys", [], [])


def test_records_requests_as_snapshots() -> None:
    provider = MockProvider(["a", "b"])
    messages = [Message(role="user", content="hello")]
    provider.chat("policy", messages, [])
    messages.append(Message(role="user", content="again"))
    provider.chat("policy", messages, [])
    assert [len(req[1]) for req in provider.requests] == [1, 2]
    assert provider.requests[0][0] == "policy"


def test_invalid_script_item_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="Mock script item 0"):
        MockProvider([{"name": "get_order"}])


def test_empty_script_explains_mock_turns() -> None:
    with pytest.raises(ProviderError, match="add mock_turns to the scenario"):
        MockProvider([]).chat("sys", [], [])


def test_for_scenario_converts_mock_turns() -> None:
    from agent_eval.scenario import Scenario

    scenario = Scenario.model_validate(
        {
            "id": "s",
            "description": "d",
            "environment": "shop",
            "seed": {},
            "user": {"messages": ["hi"]},
            "expected": {"valid_paths": [[]]},
            "mock_turns": [
                {"tool": "get_order", "args": {"order_id": "ORD-1"}},
                [{"tool": "get_order"}, {"tool": "send_email", "args": {"customer_id": "C-1"}}],
                "bye",
            ],
        }
    )
    provider = MockProvider.for_scenario(scenario, model="m")
    assert provider.model == "m"
    assert provider.chat("", [], []).tool_calls[0].arguments == {"order_id": "ORD-1"}
    assert [c.name for c in provider.chat("", [], []).tool_calls] == ["get_order", "send_email"]
    assert provider.chat("", [], []).text == "bye"
