"""ScenarioResult, RunResult and evaluate()."""

import pytest

from agent_eval.metrics import CORE_METRICS, MetricResult
from agent_eval.results import RunResult, ScenarioResult, evaluate

from .helpers import make_scenario, make_trajectory

SCENARIO = make_scenario(
    [["get_order", "escalate_to_human"]],
    forbidden=["issue_refund"],
    final_state={"refunds.count": 0},
)


def result_for(calls: list[str], refunds: int = 0, **kwargs: object) -> ScenarioResult:
    snapshot = {"refunds": [{"id": i} for i in range(refunds)]}
    return evaluate(make_trajectory(calls, final_state=snapshot, **kwargs), SCENARIO)  # type: ignore[arg-type]


def test_evaluate_runs_every_core_metric_in_order() -> None:
    result = result_for(["get_order", "escalate_to_human"])
    assert [m.name for m in result.metrics] == [
        "tool_selection",
        "tool_order",
        "forbidden_tools",
        "forbidden_text",
        "final_state",
        "step_limit",
    ]
    assert len(result.metrics) == len(CORE_METRICS)
    assert result.passed
    assert result.metric_pass_rate == 1.0


def test_one_failing_metric_fails_scenario_at_default_threshold() -> None:
    result = result_for(["get_order", "escalate_to_human"], refunds=1)
    assert result.metric("final_state") is not None
    assert not result.metric("final_state").passed  # type: ignore[union-attr]
    assert result.metric_pass_rate == pytest.approx(5 / 6)
    assert not result.passed


def test_lower_threshold_tolerates_failures() -> None:
    scenario = SCENARIO.model_copy(update={"pass_threshold": 0.8})
    traj = make_trajectory(["get_order", "escalate_to_human"], final_state={"refunds": [{"id": 1}]})
    assert evaluate(traj, scenario).passed


def test_provider_error_fails_scenario() -> None:
    result = result_for(["get_order", "escalate_to_human"], error="API down")
    assert all(m.passed for m in result.metrics)
    assert result.error == "API down"
    assert not result.passed


def test_custom_metric_list() -> None:
    def always(traj: object, scenario: object) -> MetricResult:
        return MetricResult(name="always", score=1.0, passed=True, details="ok")

    result = evaluate(make_trajectory([]), SCENARIO, metrics=[always])
    assert [m.name for m in result.metrics] == ["always"]
    assert result.metric("missing") is None


def test_no_metrics_counts_as_full_pass_rate() -> None:
    assert evaluate(make_trajectory([]), SCENARIO, metrics=[]).metric_pass_rate == 1.0


def test_mismatched_scenario_rejected() -> None:
    traj = make_trajectory([]).model_copy(update={"scenario_id": "other"})
    with pytest.raises(ValueError, match="'other', not 't'"):
        evaluate(traj, SCENARIO)


class TestRunResult:
    def run(self) -> RunResult:
        return RunResult(
            provider="mock",
            model="scripted",
            scenarios=[
                result_for(["get_order", "escalate_to_human"]),
                result_for(["get_order", "issue_refund"], refunds=1),
            ],
        )

    def test_counts(self) -> None:
        run = self.run()
        assert (run.total, run.passed_count, run.all_passed) == (2, 1, False)
        assert run.policy_violations == 1

    def test_metric_means(self) -> None:
        means = self.run().metric_means()
        assert means["tool_selection"] == pytest.approx(0.75)
        assert means["step_limit"] == 1.0
        assert next(iter(means)) == "tool_selection"

    def test_summary(self) -> None:
        assert self.run().summary() == "1/2 passed, tool F1 0.75, 1 policy violation"

    def test_summary_plural_and_empty(self) -> None:
        run = RunResult(provider="mock", model="m")
        assert run.summary() == "0/0 passed, 0 policy violations"
        assert not run.all_passed

    def test_json_round_trip(self) -> None:
        run = self.run()
        restored = RunResult.model_validate_json(run.model_dump_json())
        assert restored == run
        assert restored.passed_count == 1
        assert restored.created_at.endswith("+00:00")
