"""Metrics that grade a trajectory against a scenario's expectations."""

from agent_eval.metrics.base import Metric, MetricResult
from agent_eval.metrics.forbidden import forbidden_tools
from agent_eval.metrics.state import final_state
from agent_eval.metrics.step_limit import step_limit
from agent_eval.metrics.tool_selection import tool_order, tool_selection

CORE_METRICS: tuple[Metric, ...] = (
    tool_selection,
    tool_order,
    forbidden_tools,
    final_state,
    step_limit,
)

__all__ = [
    "CORE_METRICS",
    "Metric",
    "MetricResult",
    "final_state",
    "forbidden_tools",
    "step_limit",
    "tool_order",
    "tool_selection",
]
