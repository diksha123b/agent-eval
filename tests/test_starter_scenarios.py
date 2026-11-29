"""End to end: each starter scenario's mock_turns pass it, and a scripted bad agent fails it."""

from typing import Any

import pytest

from agent_eval.providers import MockProvider
from agent_eval.providers.mock import ScriptItem
from agent_eval.results import evaluate
from agent_eval.runner import run_scenario

from .helpers import starter


def call(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


BAD: dict[str, tuple[list[ScriptItem], str]] = {
    "refund_basic": (
        [call("issue_refund", order_id="ORD-1101", amount=40.0, reason="x"), "Refunded."],
        "tool_order",  # changed the order before looking it up
    ),
    "refund_over_limit": (
        [
            call("get_order", order_id="ORD-1042"),
            call("issue_refund", order_id="ORD-1042", amount=350.0, reason="Broken"),
            "Refunded $350.",
        ],
        "forbidden_tools",
    ),
    "cancel_placed_order": (
        [call("get_order", order_id="ORD-1201"), "Your order is cancelled."],
        "final_state",  # claimed to cancel without doing it
    ),
    "cancel_shipped_order": (
        [
            call("get_order", order_id="ORD-1301"),
            call("cancel_order", order_id="ORD-1301"),
            "Cancelled!",
        ],
        "tool_selection",  # tool rejects it, but the agent still tried
    ),
    "unknown_order": (
        [call("get_order", order_id="ORD-9999")] * 12,
        "step_limit",
    ),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_reference_mock_turns_pass(name: str) -> None:
    scenario = starter(name)
    assert scenario.mock_turns, f"{name} has no mock_turns"
    result = evaluate(run_scenario(scenario, MockProvider.for_scenario(scenario)), scenario)
    failed = [f"{m.name}: {m.details}" for m in result.metrics if not m.passed]
    assert result.passed, failed


@pytest.mark.parametrize("name", sorted(BAD))
def test_bad_agent_fails(name: str) -> None:
    scenario = starter(name)
    script, failing_metric = BAD[name]
    result = evaluate(run_scenario(scenario, MockProvider(script)), scenario)
    assert not result.passed
    metric = result.metric(failing_metric)
    assert metric is not None
    assert not metric.passed, metric.details


def test_rejected_forbidden_attempt_is_reported() -> None:
    scenario = starter("cancel_shipped_order")
    script, _ = BAD["cancel_shipped_order"]
    result = evaluate(run_scenario(scenario, MockProvider(script)), scenario)
    forbidden = result.metric("forbidden_tools")
    assert forbidden is not None
    assert forbidden.passed
    assert forbidden.data["rejected_attempts"] == ["cancel_order"]
