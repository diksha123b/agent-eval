"""The metric result model and the signature every metric follows."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from agent_eval.scenario import Scenario
from agent_eval.trajectory import Trajectory


class MetricResult(BaseModel):
    """One metric's verdict on one trajectory."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    details: str
    data: dict[str, Any] = Field(
        default_factory=dict, description="Structured extras for reports, e.g. the best path."
    )


Metric = Callable[[Trajectory, Scenario], MetricResult]
