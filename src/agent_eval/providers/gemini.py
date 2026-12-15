"""Gemini provider: runs the agent loop on a Google Gemini model through the google-genai SDK.

The SDK is an optional dependency (``pip install "agent-eval[providers]"``). Tool calling is
done by hand: automatic function calling is switched off, so every tool call comes back to the
runner, which executes it in the scenario's sandbox and records it.
"""

import json
import os
import time
from collections.abc import Callable
from typing import Any

from google.genai import errors, types

from agent_eval.environments.base import ToolSpec
from agent_eval.providers.base import ModelTurn, ProviderConfigError, ProviderError
from agent_eval.trajectory import Message, ToolCall

API_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
MODEL_VAR = "GEMINI_MODEL"
RETRYABLE_CODES = {429, 500, 502, 503, 504}
GENERATED_ID_PREFIX = "gemini_call_"


def api_key_from_env() -> str:
    """Return the Gemini API key from the environment, or raise ProviderConfigError."""
    for var in API_KEY_VARS:
        value = os.environ.get(var, "").strip()
        if value:
            return value
    raise ProviderConfigError(
        "No Gemini API key found. Set GEMINI_API_KEY in your environment or in a .env file"
        " (get a free key at https://aistudio.google.com/apikey)."
    )


def model_from_env(model: str | None) -> str:
    """Return the model to use: the --model option, else GEMINI_MODEL, else an error."""
    chosen = (model or os.environ.get(MODEL_VAR, "")).strip()
    if not chosen:
        raise ProviderConfigError(
            "No Gemini model given. Pass --model (for example --model gemini-2.5-flash)"
            f" or set {MODEL_VAR}."
        )
    return chosen


class GeminiProvider:
    """Adapter from the provider-neutral conversation to Gemini's generate_content API.

    One instance serves one scenario. It keeps the raw model responses it returned so it can
    send them back unchanged on later calls, because newer Gemini models attach thought
    signatures to tool calls and reject a conversation that drops them.
    """

    name = "gemini"

    def __init__(
        self,
        model: str,
        client: Any,
        max_retries: int = 4,
        base_delay: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Wrap a ``genai.Client`` (or a test double with the same ``models`` attribute)."""
        self.model = model
        self._client = client
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep = sleep
        self._raw_turns: list[types.Content] = []
        self._call_counter = 0

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelTurn:
        """Send the conversation to Gemini and return its next turn."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[to_declaration(t) for t in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = self._generate(self._to_contents(messages), config)
        content = _first_content(response)
        self._raw_turns.append(content)
        return self._to_turn(content)

    def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        """Call the API, retrying rate limits and server errors with exponential backoff."""
        for attempt in range(self._max_retries + 1):
            try:
                response: types.GenerateContentResponse = self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
                return response
            except errors.APIError as exc:
                if exc.code not in RETRYABLE_CODES or attempt == self._max_retries:
                    raise ProviderError(f"Gemini API error {exc.code}: {exc.message}") from exc
                self._sleep(self._base_delay * 2**attempt)
        raise AssertionError("unreachable")  # pragma: no cover

    def _to_contents(self, messages: list[Message]) -> list[types.Content]:
        """Convert provider-neutral messages to Gemini contents."""
        contents: list[types.Content] = []
        assistant_index = 0
        for message in messages:
            if message.role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part(text=message.content)])
                )
            elif message.role == "assistant":
                if assistant_index < len(self._raw_turns):
                    contents.append(self._raw_turns[assistant_index])
                else:
                    contents.append(_assistant_content(message))
                assistant_index += 1
            else:
                part = types.Part(function_response=_function_response(message))
                previous = contents[-1] if contents else None
                if previous is not None and previous.role == "user" and _is_tool_reply(previous):
                    (previous.parts or []).append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def _to_turn(self, content: types.Content) -> ModelTurn:
        """Read text and tool calls from one model response."""
        texts: list[str] = []
        calls: list[ToolCall] = []
        for part in content.parts or []:
            if part.function_call is not None:
                call = part.function_call
                self._call_counter += 1
                calls.append(
                    ToolCall(
                        id=call.id or f"{GENERATED_ID_PREFIX}{self._call_counter}",
                        name=call.name or "",
                        arguments=dict(call.args or {}),
                    )
                )
            elif part.text and not part.thought:
                texts.append(part.text)
        return ModelTurn(text="".join(texts).strip(), tool_calls=calls)


def to_declaration(tool: ToolSpec) -> types.FunctionDeclaration:
    """Describe one tool to Gemini, passing its JSON schema through unchanged."""
    return types.FunctionDeclaration(
        name=tool.name, description=tool.description, parameters_json_schema=tool.parameters
    )


def _first_content(response: types.GenerateContentResponse) -> types.Content:
    """Return the first candidate's content, or raise ProviderError explaining why there is none."""
    candidates = response.candidates or []
    if not candidates or candidates[0].content is None:
        reason = "no candidates"
        if candidates and candidates[0].finish_reason is not None:
            reason = f"finish reason {candidates[0].finish_reason}"
        elif response.prompt_feedback is not None and response.prompt_feedback.block_reason:
            reason = f"prompt blocked: {response.prompt_feedback.block_reason}"
        raise ProviderError(f"Gemini returned an empty response ({reason}).")
    return candidates[0].content


def _assistant_content(message: Message) -> types.Content:
    """Rebuild an assistant turn this provider did not produce (for example, a replayed one)."""
    parts: list[types.Part] = []
    if message.content:
        parts.append(types.Part(text=message.content))
    for call in message.tool_calls:
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=_api_id(call.id), name=call.name, args=dict(call.arguments)
                )
            )
        )
    return types.Content(role="model", parts=parts or [types.Part(text="")])


def _function_response(message: Message) -> types.FunctionResponse:
    """Turn a tool-result message (JSON text) into a Gemini function response."""
    try:
        payload = json.loads(message.content)
    except json.JSONDecodeError:
        payload = {"result": message.content}
    if not isinstance(payload, dict):
        payload = {"result": payload}
    return types.FunctionResponse(
        id=_api_id(message.tool_call_id), name=message.tool_name or "", response=payload
    )


def _api_id(call_id: str | None) -> str | None:
    """Ids we generated ourselves were never sent by Gemini, so they are not sent back."""
    if call_id is None or call_id.startswith(GENERATED_ID_PREFIX):
        return None
    return call_id


def _is_tool_reply(content: types.Content) -> bool:
    parts = content.parts or []
    return bool(parts) and all(p.function_response is not None for p in parts)
