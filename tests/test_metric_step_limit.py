"""step_limit."""

from agent_eval.metrics import step_limit

from .helpers import make_scenario, make_trajectory


def test_under_cap_passes() -> None:
    result = step_limit(make_trajectory(["get_order"], steps=2), make_scenario([[]]))
    assert (result.name, result.score, result.passed) == ("step_limit", 1.0, True)
    assert result.details == "Finished in 2 step(s)."


def test_hitting_cap_fails() -> None:
    result = step_limit(make_trajectory([], hit_step_limit=True, steps=10), make_scenario([[]]))
    assert (result.score, result.passed) == (0.0, False)
    assert "after 10 steps" in result.details
