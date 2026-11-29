"""Final-state metric: dotted-path checks against the database snapshot after the run."""

import math
from typing import Any

from agent_eval.metrics.base import MetricResult
from agent_eval.scenario import Scenario, parse_state_path
from agent_eval.trajectory import Trajectory


def lookup(snapshot: dict[str, Any], key: str) -> Any:
    """Resolve a final_state key against a snapshot; raises LookupError if it cannot."""
    path = parse_state_path(key)
    rows = snapshot.get(path.table)
    if rows is None:
        raise LookupError(f"no table {path.table!r}")
    if path.is_count:
        return len(rows)
    for row in rows:
        if str(row.get("id")) == path.row_id:
            if path.column not in row:
                raise LookupError(f"{path.table} rows have no column {path.column!r}")
            return row[path.column]
    raise LookupError(f"no row with id {path.row_id!r} in {path.table}")


def values_equal(actual: Any, expected: Any) -> bool:
    """Equality that treats ints and floats alike (350 == 350.0); bools only equal bools."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, int | float) and isinstance(expected, int | float):
        return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    return bool(actual == expected)


def _check(snapshot: dict[str, Any], key: str, expected: Any) -> str | None:
    """None if the check holds, else a short reason."""
    try:
        actual = lookup(snapshot, key)
    except LookupError as exc:
        return f"{key}: {exc}"
    if not values_equal(actual, expected):
        return f"{key}: expected {expected!r}, got {actual!r}"
    return None


def final_state(trajectory: Trajectory, scenario: Scenario) -> MetricResult:
    """Share of final_state checks that hold; passes only when all hold."""
    checks = scenario.expected.final_state
    if not checks:
        return MetricResult(name="final_state", score=1.0, passed=True, details="No state checks.")
    failures = [
        reason
        for key, expected in checks.items()
        if (reason := _check(trajectory.final_state, key, expected)) is not None
    ]
    held = len(checks) - len(failures)
    score = held / len(checks)
    details = f"{held}/{len(checks)} state checks hold."
    if failures:
        details += " Failed: " + "; ".join(failures) + "."
    return MetricResult(
        name="final_state",
        score=score,
        passed=not failures,
        details=details,
        data={"failures": failures},
    )
