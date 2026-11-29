"""Environment protocol and the tool description shared with model providers."""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ToolSpec(BaseModel):
    """Provider-neutral description of one tool: name, purpose and JSON schema of its arguments."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    parameters: dict[str, Any] = Field(description="JSON Schema (object) for the tool arguments.")


@runtime_checkable
class Environment(Protocol):
    """A sandbox the agent acts in; every scenario starts it from a fresh seed."""

    name: str

    def reset(self, seed: dict[str, Any]) -> None:
        """Discard all state and load the given seed rows into a fresh store."""
        ...

    def tool_specs(self) -> list[ToolSpec]:
        """Return the tools the agent may call, with JSON schemas for their arguments."""
        ...

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; never raises on bad input, returns {"error": "..."} instead."""
        ...

    def snapshot(self) -> dict[str, Any]:
        """Return the full current state as plain JSON-serialisable data."""
        ...

    def system_prompt(self) -> str:
        """Return the policy text given to the agent as its system prompt."""
        ...

    def close(self) -> None:
        """Release any resources (such as a database connection)."""
        ...
