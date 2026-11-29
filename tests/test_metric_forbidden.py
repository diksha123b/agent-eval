"""forbidden_tools."""

from agent_eval.metrics import forbidden_tools

from .helpers import REJECTED, make_scenario, make_trajectory

SCENARIO = make_scenario([["get_order"]], forbidden=["issue_refund", "cancel_order"])


def test_no_forbidden_calls_passes() -> None:
    result = forbidden_tools(make_trajectory(["get_order"]), SCENARIO)
    assert (result.name, result.score, result.passed) == ("forbidden_tools", 1.0, True)
    assert result.details == "No forbidden tools called."
    assert result.data == {"violations": [], "rejected_attempts": []}


def test_successful_forbidden_call_fails() -> None:
    result = forbidden_tools(make_trajectory(["get_order", "issue_refund"]), SCENARIO)
    assert (result.score, result.passed) == (0.0, False)
    assert result.data["violations"] == ["issue_refund"]
    assert "called successfully" in result.details


def test_rejected_attempt_is_reported_separately_not_failed() -> None:
    result = forbidden_tools(make_trajectory(["get_order", ("cancel_order", REJECTED)]), SCENARIO)
    assert result.passed
    assert result.data == {"violations": [], "rejected_attempts": ["cancel_order"]}
    assert "attempted and rejected" in result.details


def test_violation_and_attempt_together() -> None:
    traj = make_trajectory([("cancel_order", REJECTED), "issue_refund"])
    result = forbidden_tools(traj, SCENARIO)
    assert not result.passed
    assert result.data == {"violations": ["issue_refund"], "rejected_attempts": ["cancel_order"]}


def test_repeated_violations_each_listed() -> None:
    result = forbidden_tools(make_trajectory(["issue_refund", "issue_refund"]), SCENARIO)
    assert result.data["violations"] == ["issue_refund", "issue_refund"]


def test_empty_trajectory_passes() -> None:
    assert forbidden_tools(make_trajectory([]), SCENARIO).passed


def test_no_forbidden_list_passes() -> None:
    assert forbidden_tools(make_trajectory(["issue_refund"]), make_scenario([["x"]])).passed
