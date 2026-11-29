"""Step-limit metric: fails when the agent ran into the runner's step cap."""

from agent_eval.metrics.base import MetricResult
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Trajectory


def step_limit(trajectory: Trajectory, scenario: Scenario) -> MetricResult:
    """Score 0 if the run hit the step cap, else 1."""
    if trajectory.hit_step_limit:
        return MetricResult(
            name="step_limit",
            score=0.0,
            passed=False,
            details=f"Hit the step cap after {trajectory.steps} steps without finishing.",
        )
    return MetricResult(
        name="step_limit",
        score=1.0,
        passed=True,
        details=f"Finished in {trajectory.steps} step(s).",
    )
