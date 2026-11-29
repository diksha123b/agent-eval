"""A scripted provider for offline tests: returns a fixed list of turns, one per chat call."""

from collections.abc import Sequence
from typing import Any

from agent_eval.environments.base import ToolSpec
from agent_eval.providers.base import ModelTurn, ProviderError
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Message, ToolCall

ScriptItem = ModelTurn | str | dict[str, Any] | list[dict[str, Any]]


class MockProvider:
    """Replays a script of turns and records every request it receives.

    Script items can be a ``ModelTurn``, a string (a final text reply), a dict
    ``{"tool": name, "args": {...}}`` (one tool call) or a list of such dicts
    (several tool calls in one turn). Running past the end raises ProviderError.
    """

    name = "mock"

    def __init__(self, script: Sequence[ScriptItem], model: str = "scripted") -> None:
        """Build the provider from a script; invalid items raise ValueError immediately."""
        self.model = model
        self._call_counter = 0
        self._turns = [self._to_turn(item, i) for i, item in enumerate(script)]
        self._position = 0
        self.requests: list[tuple[str, list[Message], list[ToolSpec]]] = []

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelTurn:
        """Return the next scripted turn."""
        self.requests.append((system, [m.model_copy(deep=True) for m in messages], list(tools)))
        if not self._turns:
            raise ProviderError(
                "Mock script is empty; add mock_turns to the scenario to run it with"
                " --provider mock."
            )
        if self._position >= len(self._turns):
            raise ProviderError(
                f"Mock script exhausted after {len(self._turns)} turns;"
                " add more turns to the script."
            )
        turn = self._turns[self._position]
        self._position += 1
        return turn

    @classmethod
    def for_scenario(cls, scenario: Scenario, model: str = "scripted") -> "MockProvider":
        """A mock that replays the scenario's mock_turns."""
        script: list[ScriptItem] = []
        for turn in scenario.mock_turns:
            if isinstance(turn, str):
                script.append(turn)
            elif isinstance(turn, list):
                script.append([call.model_dump() for call in turn])
            else:
                script.append(turn.model_dump())
        return cls(script, model=model)

    @property
    def remaining(self) -> int:
        """Number of scripted turns not yet returned."""
        return len(self._turns) - self._position

    def _to_turn(self, item: ScriptItem, index: int) -> ModelTurn:
        if isinstance(item, ModelTurn):
            return item
        if isinstance(item, str):
            return ModelTurn(text=item)
        calls = [item] if isinstance(item, dict) else item
        return ModelTurn(tool_calls=[self._to_call(c, index) for c in calls])

    def _to_call(self, item: dict[str, Any], index: int) -> ToolCall:
        if not isinstance(item, dict) or "tool" not in item:
            raise ValueError(
                f"Mock script item {index}: expected {{'tool': name, 'args': {{...}}}}"
            )
        self._call_counter += 1
        return ToolCall(
            id=f"call_{self._call_counter}",
            name=str(item["tool"]),
            arguments=dict(item.get("args", {})),
        )
