"""Builders for trajectories and scenarios used by metric tests."""

from pathlib import Path
from typing import Any

from agent_eval.scenario import Scenario, load_scenario
from agent_eval.trajectory import ToolCall, ToolCallRecord, Trajectory

SCENARIO_DIR = Path(__file__).parents[1] / "scenarios" / "shop"


def starter(name: str) -> Scenario:
    return load_scenario(SCENARIO_DIR / f"{name}.yaml")


def make_scenario(
    valid_paths: list[list[str]],
    forbidden: list[str] | None = None,
    final_state: dict[str, Any] | None = None,
    pass_threshold: float = 1.0,
) -> Scenario:
    return Scenario.model_validate(
        {
            "id": "t",
            "description": "test",
            "environment": "shop",
            "seed": {},
            "user": {"messages": ["hi"]},
            "expected": {
                "valid_paths": valid_paths,
                "forbidden_tools": forbidden or [],
                "final_state": final_state or {},
            },
            "pass_threshold": pass_threshold,
        }
    )


def make_trajectory(
    calls: list[str | tuple[str, dict[str, Any]]],
    *,
    final_state: dict[str, Any] | None = None,
    hit_step_limit: bool = False,
    steps: int | None = None,
    error: str | None = None,
) -> Trajectory:
    """calls: tool names (they succeed) or (name, result) pairs, e.g. ("x", {"error": "no"})."""
    records = []
    for i, item in enumerate(calls, start=1):
        name, result = (item, {"ok": True}) if isinstance(item, str) else item
        records.append(ToolCallRecord(step=i, call=ToolCall(id=f"c{i}", name=name), result=result))
    return Trajectory(
        scenario_id="t",
        provider="mock",
        model="scripted",
        system_prompt="",
        tool_calls=records,
        final_state=final_state or {},
        steps=steps if steps is not None else len(records) + 1,
        hit_step_limit=hit_step_limit,
        error=error,
    )


REJECTED = {"error": "rejected by tool"}
