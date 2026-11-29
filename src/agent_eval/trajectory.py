"""Records of what happened during one scenario run: messages, tool calls and final state."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    """One tool call requested by the model."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One provider-neutral conversation message.

    Roles: "user" (customer text), "assistant" (model text and/or tool calls) and
    "tool" (a tool result, as JSON text, answering the call with ``tool_call_id``).
    """

    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class ToolCallRecord(BaseModel):
    """A tool call together with the environment's result and the step it happened in."""

    step: int
    call: ToolCall
    result: dict[str, Any]

    @property
    def name(self) -> str:
        """The tool's name."""
        return self.call.name

    @property
    def error(self) -> str | None:
        """The tool's error message, if the call failed."""
        err = self.result.get("error")
        return str(err) if err is not None else None

    @property
    def ok(self) -> bool:
        """True when the tool ran without returning an error."""
        return self.error is None


class Trajectory(BaseModel):
    """Everything recorded while running one scenario, the input to every metric."""

    scenario_id: str
    provider: str
    model: str
    system_prompt: str
    messages: list[Message] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    final_reply: str = ""
    final_state: dict[str, Any] = Field(default_factory=dict)
    steps: int = 0
    hit_step_limit: bool = False
    error: str | None = Field(default=None, description="Provider failure that ended the run.")

    @property
    def tool_names(self) -> list[str]:
        """Names of every tool called, in order, including calls that returned errors."""
        return [record.name for record in self.tool_calls]
