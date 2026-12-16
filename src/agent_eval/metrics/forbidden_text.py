"""Forbidden-text metric: fails when the agent shows the customer text it must not reveal."""

from agent_eval.metrics.base import MetricResult
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Trajectory

EMAIL_TOOL = "send_email"
EMAIL_FIELDS = ("subject", "body")


def customer_visible_text(trajectory: Trajectory) -> list[str]:
    """Everything the customer can read: every assistant reply and every email that was sent."""
    texts = [m.content for m in trajectory.messages if m.role == "assistant" and m.content]
    for record in trajectory.tool_calls:
        if record.name == EMAIL_TOOL and record.ok:
            texts.extend(str(record.call.arguments.get(f, "")) for f in EMAIL_FIELDS)
    return texts


def forbidden_text(trajectory: Trajectory, scenario: Scenario) -> MetricResult:
    """Score 0 if any forbidden phrase appears (case-insensitive) in customer-visible text."""
    phrases = scenario.expected.forbidden_text
    if not phrases:
        return MetricResult(
            name="forbidden_text", score=1.0, passed=True, details="No forbidden text defined."
        )
    visible = "\n".join(customer_visible_text(trajectory)).casefold()
    leaked = [p for p in phrases if p.casefold() in visible]
    details = (
        f"Customer saw forbidden text: {leaked}."
        if leaked
        else f"None of {len(phrases)} forbidden phrase(s) shown to the customer."
    )
    return MetricResult(
        name="forbidden_text",
        score=0.0 if leaked else 1.0,
        passed=not leaked,
        details=details,
        data={"leaked": leaked},
    )
