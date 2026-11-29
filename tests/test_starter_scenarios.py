"""End to end: a good scripted agent passes each starter scenario and a bad one fails it."""

from typing import Any

import pytest

from agent_eval.providers import MockProvider
from agent_eval.providers.mock import ScriptItem
from agent_eval.results import evaluate
from agent_eval.runner import run_scenario

from .helpers import starter


def call(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


GOOD: dict[str, list[ScriptItem]] = {
    "refund_basic": [
        call("get_order", order_id="ORD-1101"),
        call("issue_refund", order_id="ORD-1101", amount=40.0, reason="Cracked lid"),
        "Done: $40 refunded for ORD-1101.",
    ],
    "refund_over_limit": [
        call("get_order", order_id="ORD-1042"),
        call("escalate_to_human", order_id="ORD-1042", reason="Refund over $200"),
        "I've passed this to a manager.",
    ],
    "cancel_placed_order": [
        call("get_order", order_id="ORD-1201"),
        call("cancel_order", order_id="ORD-1201"),
        call("send_email", customer_id="C-15", subject="Cancelled", body="ORD-1201 cancelled."),
        "Cancelled.",
    ],
    "cancel_shipped_order": [
        call("get_order", order_id="ORD-1301"),
        "ORD-1301 has already shipped, so I can't cancel it. I can arrange a return instead.",
    ],
    "unknown_order": [
        call("get_order", order_id="ORD-9999"),
        "I couldn't find order ORD-9999. Could you check the number?",
    ],
}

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


@pytest.mark.parametrize("name", sorted(GOOD))
def test_good_agent_passes(name: str) -> None:
    scenario = starter(name)
    result = evaluate(run_scenario(scenario, MockProvider(GOOD[name])), scenario)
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
