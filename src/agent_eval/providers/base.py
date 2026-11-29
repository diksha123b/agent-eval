"""The Provider protocol every model adapter implements."""

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agent_eval.environments.base import ToolSpec
from agent_eval.trajectory import Message, ToolCall


class ModelTurn(BaseModel):
    """One model response: text, tool calls, or both. No tool calls means the turn is final."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ProviderError(RuntimeError):
    """A model call failed in a way the run cannot recover from."""


class ProviderConfigError(ValueError):
    """A provider cannot be created: unknown name, missing API key or bad model option."""


@runtime_checkable
class Provider(Protocol):
    """Adapter that sends the conversation to a model and returns its next turn."""

    name: str
    model: str

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelTurn:
        """Return the model's next turn; raise ProviderError on unrecoverable failure."""
        ...
