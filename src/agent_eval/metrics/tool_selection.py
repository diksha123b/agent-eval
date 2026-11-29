"""Tool-selection F1 and tool-order metrics against a scenario's valid paths."""

from collections import Counter

from agent_eval.metrics.base import MetricResult
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Trajectory


def f1(pred: list[str], gold: list[str]) -> float:
    """F1 of two multisets of tool names; two empty lists score 1.0."""
    if not pred and not gold:
        return 1.0
    tp = sum((Counter(pred) & Counter(gold)).values())
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def tool_selection_f1(called: list[str], valid_paths: list[list[str]]) -> float:
    """Best F1 of the called tools against any valid path."""
    return max(f1(called, path) for path in valid_paths)


def is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    """True when every item of needle appears in haystack in the same order."""
    remaining = iter(haystack)
    return all(item in remaining for item in needle)


def best_path(called: list[str], valid_paths: list[list[str]]) -> list[str]:
    """The valid path with the highest F1; ties prefer a path the calls follow in order."""
    return max(valid_paths, key=lambda path: (f1(called, path), is_subsequence(path, called)))


def _diff(called: list[str], path: list[str]) -> tuple[list[str], list[str]]:
    extra = sorted((Counter(called) - Counter(path)).elements())
    missing = sorted((Counter(path) - Counter(called)).elements())
    return extra, missing


def tool_selection(trajectory: Trajectory, scenario: Scenario) -> MetricResult:
    """Score which tools were called (as a multiset, errors included) against the best path."""
    called = trajectory.tool_names
    path = best_path(called, scenario.expected.valid_paths)
    score = f1(called, path)
    extra, missing = _diff(called, path)
    if score == 1.0:
        details = f"Called tools match valid path {path}."
    else:
        parts = [f"best valid path {path}"]
        if extra:
            parts.append(f"unexpected calls {extra}")
        if missing:
            parts.append(f"missing calls {missing}")
        details = f"F1 {score:.2f}: " + "; ".join(parts) + "."
    return MetricResult(
        name="tool_selection",
        score=score,
        passed=score == 1.0,
        details=details,
        data={"called": called, "best_path": path, "extra": extra, "missing": missing},
    )


def tool_order(trajectory: Trajectory, scenario: Scenario) -> MetricResult:
    """1.0 when the calls contain the best valid path as an ordered subsequence."""
    called = trajectory.tool_names
    path = best_path(called, scenario.expected.valid_paths)
    in_order = is_subsequence(path, called)
    details = (
        f"Calls follow {path} in order."
        if in_order
        else f"Calls {called} do not contain {path} in order."
    )
    return MetricResult(
        name="tool_order",
        score=1.0 if in_order else 0.0,
        passed=in_order,
        details=details,
        data={"called": called, "best_path": path},
    )
