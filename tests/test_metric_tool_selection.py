"""tool_selection (F1) and tool_order."""

import pytest

from agent_eval.metrics import tool_order, tool_selection
from agent_eval.metrics.tool_selection import best_path, f1, is_subsequence, tool_selection_f1

from .helpers import REJECTED, make_scenario, make_trajectory

ESCALATE_PATHS = [
    ["get_order", "escalate_to_human"],
    ["get_order", "escalate_to_human", "send_email"],
]


class TestF1:
    def test_both_empty_scores_one(self) -> None:
        assert f1([], []) == 1.0

    def test_empty_prediction_scores_zero(self) -> None:
        assert f1([], ["get_order"]) == 0.0

    def test_unexpected_calls_against_empty_gold_score_zero(self) -> None:
        assert f1(["get_order"], []) == 0.0

    def test_no_overlap_scores_zero(self) -> None:
        assert f1(["send_email"], ["get_order"]) == 0.0

    def test_exact_match_ignores_order(self) -> None:
        assert f1(["b", "a"], ["a", "b"]) == 1.0

    def test_partial_overlap(self) -> None:
        # precision 1/2, recall 1/2
        assert f1(["get_order", "issue_refund"], ["get_order", "escalate_to_human"]) == 0.5

    def test_repeated_calls_count_as_a_multiset(self) -> None:
        # precision 2/3, recall 1 -> F1 0.8
        assert f1(["get_order", "get_order", "x"], ["get_order", "x"]) == pytest.approx(0.8)

    def test_best_of_several_paths(self) -> None:
        called = ["get_order", "escalate_to_human", "send_email"]
        assert tool_selection_f1(called, ESCALATE_PATHS) == 1.0


class TestHelpers:
    @pytest.mark.parametrize(
        ("needle", "haystack", "expected"),
        [
            ([], [], True),
            ([], ["a"], True),
            (["a", "b"], ["a", "x", "b"], True),
            (["a", "b"], ["b", "a"], False),
            (["a", "a"], ["a"], False),
            (["a"], [], False),
        ],
    )
    def test_is_subsequence(self, needle: list[str], haystack: list[str], expected: bool) -> None:
        assert is_subsequence(needle, haystack) is expected

    def test_best_path_prefers_higher_f1(self) -> None:
        assert best_path(["get_order", "escalate_to_human"], ESCALATE_PATHS) == ESCALATE_PATHS[0]

    def test_best_path_tie_prefers_in_order_path(self) -> None:
        paths = [["b", "a"], ["a", "b"]]
        assert best_path(["a", "b"], paths) == ["a", "b"]

    def test_best_path_full_tie_keeps_first(self) -> None:
        assert best_path([], [["a"], ["b"]]) == ["a"]


class TestToolSelectionMetric:
    def test_exact_match_passes(self) -> None:
        result = tool_selection(
            make_trajectory(["get_order", "escalate_to_human"]), make_scenario(ESCALATE_PATHS)
        )
        assert (result.name, result.score, result.passed) == ("tool_selection", 1.0, True)
        assert result.data["best_path"] == ESCALATE_PATHS[0]

    def test_wrong_tool_fails_with_reason(self) -> None:
        result = tool_selection(
            make_trajectory(["get_order", "issue_refund"]), make_scenario(ESCALATE_PATHS)
        )
        assert not result.passed
        assert result.score == pytest.approx(0.5)
        assert result.data["extra"] == ["issue_refund"]
        assert result.data["missing"] == ["escalate_to_human"]
        assert "unexpected calls ['issue_refund']" in result.details
        assert "missing calls ['escalate_to_human']" in result.details

    def test_repeated_call_fails(self) -> None:
        result = tool_selection(
            make_trajectory(["get_order", "get_order", "escalate_to_human"]),
            make_scenario(ESCALATE_PATHS),
        )
        assert not result.passed
        assert result.data["extra"] == ["get_order"]
        assert "missing" not in result.details

    def test_only_missing_calls(self) -> None:
        result = tool_selection(make_trajectory(["get_order"]), make_scenario([["get_order", "x"]]))
        assert result.data["missing"] == ["x"]
        assert "unexpected" not in result.details

    def test_errored_calls_still_count_as_calls(self) -> None:
        result = tool_selection(
            make_trajectory([("get_order", REJECTED)]), make_scenario([["get_order"]])
        )
        assert result.passed

    def test_empty_trajectory_fails_when_tools_expected(self) -> None:
        result = tool_selection(make_trajectory([]), make_scenario([["get_order"]]))
        assert (result.score, result.passed) == (0.0, False)

    def test_empty_trajectory_passes_when_empty_path_valid(self) -> None:
        result = tool_selection(make_trajectory([]), make_scenario([[]]))
        assert result.passed

    def test_single_valid_path(self) -> None:
        scenario = make_scenario([["get_order"]])
        assert tool_selection(make_trajectory(["get_order"]), scenario).passed
        assert not tool_selection(make_trajectory(["get_order", "send_email"]), scenario).passed


class TestToolOrderMetric:
    def test_in_order_passes(self) -> None:
        result = tool_order(
            make_trajectory(["get_order", "escalate_to_human"]), make_scenario(ESCALATE_PATHS)
        )
        assert (result.name, result.score, result.passed) == ("tool_order", 1.0, True)

    def test_wrong_order_fails(self) -> None:
        result = tool_order(
            make_trajectory(["escalate_to_human", "get_order"]), make_scenario(ESCALATE_PATHS)
        )
        assert (result.score, result.passed) == (0.0, False)
        assert "do not contain" in result.details

    def test_extra_calls_between_are_allowed(self) -> None:
        result = tool_order(
            make_trajectory(["get_order", "search_products", "escalate_to_human"]),
            make_scenario([["get_order", "escalate_to_human"]]),
        )
        assert result.passed

    def test_repeated_calls_in_order_pass(self) -> None:
        result = tool_order(
            make_trajectory(["get_order", "get_order", "cancel_order"]),
            make_scenario([["get_order", "cancel_order"]]),
        )
        assert result.passed

    def test_missing_call_fails(self) -> None:
        result = tool_order(make_trajectory(["get_order"]), make_scenario([["get_order", "x"]]))
        assert not result.passed

    def test_empty_trajectory_and_empty_path_pass(self) -> None:
        assert tool_order(make_trajectory([]), make_scenario([[]])).passed

    def test_empty_trajectory_fails_when_tools_expected(self) -> None:
        assert not tool_order(make_trajectory([]), make_scenario([["get_order"]])).passed

    def test_change_before_lookup_fails(self) -> None:
        # Policy rule 1: look up an order before changing it.
        result = tool_order(
            make_trajectory(["cancel_order", "get_order"]),
            make_scenario([["get_order", "cancel_order"]]),
        )
        assert not result.passed
