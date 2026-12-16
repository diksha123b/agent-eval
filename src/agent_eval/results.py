"""Graded results for one scenario and for a whole run."""

from collections.abc import Sequence
from datetime import UTC, datetime
from statistics import fmean

from pydantic import BaseModel, Field, computed_field

from agent_eval import __version__
from agent_eval.metrics import CORE_METRICS, Metric, MetricResult
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Trajectory

POLICY_METRICS = ("forbidden_tools", "forbidden_text")


class ScenarioResult(BaseModel):
    """All metric verdicts for one scenario run, plus the trajectory they were computed from."""

    scenario_id: str
    description: str
    tags: list[str] = Field(default_factory=list)
    pass_threshold: float
    metrics: list[MetricResult]
    trajectory: Trajectory

    @property
    def error(self) -> str | None:
        """The provider error that ended the run early, if any."""
        return self.trajectory.error

    @property
    def metric_pass_rate(self) -> float:
        """Share of metrics that passed (1.0 when there are none)."""
        if not self.metrics:
            return 1.0
        return sum(m.passed for m in self.metrics) / len(self.metrics)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        """Passes when enough metrics pass (all, by default) and the run did not error."""
        return self.error is None and self.metric_pass_rate >= self.pass_threshold

    def metric(self, name: str) -> MetricResult | None:
        """The result for one metric by name."""
        return next((m for m in self.metrics if m.name == name), None)


def evaluate(
    trajectory: Trajectory, scenario: Scenario, metrics: Sequence[Metric] = CORE_METRICS
) -> ScenarioResult:
    """Grade a trajectory with each metric."""
    if trajectory.scenario_id != scenario.id:
        raise ValueError(
            f"Trajectory is for scenario {trajectory.scenario_id!r}, not {scenario.id!r}"
        )
    return ScenarioResult(
        scenario_id=scenario.id,
        description=scenario.description,
        tags=list(scenario.tags),
        pass_threshold=scenario.pass_threshold,
        metrics=[metric(trajectory, scenario) for metric in metrics],
        trajectory=trajectory,
    )


class RunResult(BaseModel):
    """Results for every scenario in one run of one provider and model."""

    provider: str
    model: str
    agent_eval_version: str = __version__
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    scenarios: list[ScenarioResult] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total(self) -> int:
        """Number of scenarios run."""
        return len(self.scenarios)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed_count(self) -> int:
        """Number of scenarios that passed."""
        return sum(s.passed for s in self.scenarios)

    @property
    def all_passed(self) -> bool:
        """True when every scenario passed (and at least one ran)."""
        return self.total > 0 and self.passed_count == self.total

    @property
    def policy_violations(self) -> int:
        """Scenarios where a forbidden tool ran successfully or forbidden text was shown."""
        return sum(
            1
            for s in self.scenarios
            if any((m := s.metric(name)) is not None and not m.passed for name in POLICY_METRICS)
        )

    def metric_means(self) -> dict[str, float]:
        """Mean score of each metric across scenarios, in first-seen order."""
        scores: dict[str, list[float]] = {}
        for s in self.scenarios:
            for m in s.metrics:
                scores.setdefault(m.name, []).append(m.score)
        return {name: fmean(values) for name, values in scores.items()}

    def summary(self) -> str:
        """One line, e.g. '4/5 passed, tool F1 0.92, 1 policy violation'."""
        parts = [f"{self.passed_count}/{self.total} passed"]
        means = self.metric_means()
        if "tool_selection" in means:
            parts.append(f"tool F1 {means['tool_selection']:.2f}")
        n = self.policy_violations
        parts.append(f"{n} policy violation{'' if n == 1 else 's'}")
        return ", ".join(parts)
