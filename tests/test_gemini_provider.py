"""Gemini provider: format conversion, retries and errors, tested offline with a fake client."""

import os
from typing import Any

import pytest
from google.genai import errors, types

from agent_eval.environments.base import ToolSpec
from agent_eval.providers import ProviderConfigError, ProviderError
from agent_eval.providers.gemini import (
    GeminiProvider,
    api_key_from_env,
    model_from_env,
    to_declaration,
)
from agent_eval.providers.registry import make_provider_factory
from agent_eval.results import evaluate
from agent_eval.runner import run_scenario
from agent_eval.trajectory import Message, ToolCall

from .helpers import starter

TOOL = ToolSpec(
    name="get_order",
    description="Look up an order.",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
)


def call_part(name: str, args: dict[str, Any], call_id: str | None = None) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(id=call_id, name=name, args=args),
        thought_signature=b"sig",
    )


def response(*parts: types.Part) -> types.GenerateContentResponse:
    content = types.Content(role="model", parts=list(parts))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=types.FinishReason.STOP)]
    )


class FakeModels:
    """Stands in for client.models: returns queued responses (or raises queued errors)."""

    def __init__(self, replies: list[types.GenerateContentResponse | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.requests.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeClient:
    def __init__(self, replies: list[types.GenerateContentResponse | Exception]) -> None:
        self.models = FakeModels(replies)


def provider(
    replies: list[types.GenerateContentResponse | Exception],
) -> tuple[GeminiProvider, FakeModels, list[float]]:
    client = FakeClient(replies)
    sleeps: list[float] = []
    return GeminiProvider("gemini-test", client, sleep=sleeps.append), client.models, sleeps


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"code": code, "message": f"err {code}"}})


class TestRequests:
    def test_sends_system_prompt_tools_and_disables_auto_calling(self) -> None:
        gemini, models, _ = provider([response(types.Part(text="Hello"))])
        gemini.chat("Be polite.", [Message(role="user", content="hi")], [TOOL])
        request = models.requests[0]
        assert request["model"] == "gemini-test"
        config = request["config"]
        assert config.system_instruction == "Be polite."
        assert config.automatic_function_calling.disable is True
        declaration = config.tools[0].function_declarations[0]
        assert declaration.name == "get_order"
        assert declaration.parameters_json_schema == TOOL.parameters
        assert request["contents"] == [types.Content(role="user", parts=[types.Part(text="hi")])]

    def test_to_declaration(self) -> None:
        declaration = to_declaration(TOOL)
        assert declaration.description == "Look up an order."

    def test_replays_raw_model_turns_and_groups_tool_results(self) -> None:
        first = response(
            call_part("get_order", {"order_id": "A"}, "id-1"),
            call_part("get_order", {"order_id": "B"}, "id-2"),
        )
        gemini, models, _ = provider([first, response(types.Part(text="Done"))])
        messages = [Message(role="user", content="check A and B")]
        turn = gemini.chat("sys", messages, [TOOL])
        messages.append(Message(role="assistant", tool_calls=turn.tool_calls))
        for call in turn.tool_calls:
            messages.append(
                Message(
                    role="tool",
                    content='{"status": "placed"}',
                    tool_call_id=call.id,
                    tool_name=call.name,
                )
            )
        gemini.chat("sys", messages, [TOOL])

        contents = models.requests[1]["contents"]
        assert len(contents) == 3
        assert contents[1] is first.candidates[0].content  # thought signatures kept
        replies = contents[2].parts
        assert contents[2].role == "user"
        assert [p.function_response.id for p in replies] == ["id-1", "id-2"]
        assert replies[0].function_response.name == "get_order"
        assert replies[0].function_response.response == {"status": "placed"}

    def test_rebuilds_assistant_turns_it_did_not_produce(self) -> None:
        gemini, models, _ = provider([response(types.Part(text="ok"))])
        messages = [
            Message(role="user", content="hi"),
            Message(
                role="assistant",
                content="Looking",
                tool_calls=[ToolCall(id="gemini_call_9", name="get_order", arguments={"x": 1})],
            ),
            Message(role="tool", content="not json", tool_call_id="gemini_call_9", tool_name="g"),
            Message(role="tool", content="[1, 2]", tool_call_id="real-id", tool_name="g"),
            Message(role="assistant"),
        ]
        gemini.chat("sys", messages, [TOOL])
        contents = models.requests[0]["contents"]
        rebuilt = contents[1]
        assert rebuilt.role == "model"
        assert rebuilt.parts[0].text == "Looking"
        assert rebuilt.parts[1].function_call.id is None  # generated ids are not sent
        assert rebuilt.parts[1].function_call.args == {"x": 1}
        results = contents[2].parts
        assert results[0].function_response.response == {"result": "not json"}
        assert results[1].function_response.response == {"result": [1, 2]}
        assert results[1].function_response.id == "real-id"
        assert contents[3] == types.Content(role="model", parts=[types.Part(text="")])


class TestResponses:
    def test_text_reply(self) -> None:
        gemini, _, _ = provider([response(types.Part(text="Hi "), types.Part(text="there"))])
        turn = gemini.chat("sys", [Message(role="user", content="hi")], [])
        assert turn.text == "Hi there"
        assert turn.tool_calls == []

    def test_tool_calls_get_ids_and_thoughts_are_skipped(self) -> None:
        reply = response(
            types.Part(text="thinking...", thought=True),
            call_part("get_order", {"order_id": "A"}),
            call_part("get_order", {}, "server-id"),
        )
        gemini, _, _ = provider([reply])
        turn = gemini.chat("sys", [Message(role="user", content="hi")], [TOOL])
        assert turn.text == ""
        assert [c.id for c in turn.tool_calls] == ["gemini_call_1", "server-id"]
        assert turn.tool_calls[0].arguments == {"order_id": "A"}

    def test_empty_response_raises(self) -> None:
        gemini, _, _ = provider([types.GenerateContentResponse(candidates=[])])
        with pytest.raises(ProviderError, match="no candidates"):
            gemini.chat("sys", [Message(role="user", content="hi")], [])

    def test_blocked_prompt_reason_is_reported(self) -> None:
        blocked = types.GenerateContentResponse(
            candidates=[],
            prompt_feedback=types.GenerateContentResponsePromptFeedback(
                block_reason=types.BlockedReason.SAFETY
            ),
        )
        gemini, _, _ = provider([blocked])
        with pytest.raises(ProviderError, match="prompt blocked"):
            gemini.chat("sys", [Message(role="user", content="hi")], [])

    def test_finish_reason_without_content_is_reported(self) -> None:
        empty = types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason=types.FinishReason.MAX_TOKENS)]
        )
        gemini, _, _ = provider([empty])
        with pytest.raises(ProviderError, match="MAX_TOKENS"):
            gemini.chat("sys", [Message(role="user", content="hi")], [])


class TestRetries:
    def test_retries_rate_limits_with_backoff(self) -> None:
        gemini, models, sleeps = provider(
            [api_error(429), api_error(503), response(types.Part(text="ok"))]
        )
        assert gemini.chat("sys", [Message(role="user", content="hi")], []).text == "ok"
        assert sleeps == [1.0, 2.0]
        assert len(models.requests) == 3

    def test_gives_up_after_max_retries(self) -> None:
        gemini, _, sleeps = provider([api_error(429)] * 5)
        with pytest.raises(ProviderError, match="429"):
            gemini.chat("sys", [Message(role="user", content="hi")], [])
        assert len(sleeps) == 4

    def test_client_errors_are_not_retried(self) -> None:
        gemini, _, sleeps = provider([api_error(400)])
        with pytest.raises(ProviderError, match="400: err 400"):
            gemini.chat("sys", [Message(role="user", content="hi")], [])
        assert sleeps == []


class TestConfig:
    def test_api_key_from_either_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "k2")
        assert api_key_from_env() == "k2"
        monkeypatch.setenv("GEMINI_API_KEY", "k1")
        assert api_key_from_env() == "k1"

    def test_missing_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(ProviderConfigError, match="GEMINI_API_KEY"):
            api_key_from_env()

    def test_model_option_then_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_MODEL", "from-env")
        assert model_from_env("from-flag") == "from-flag"
        assert model_from_env(None) == "from-env"
        monkeypatch.delenv("GEMINI_MODEL")
        with pytest.raises(ProviderConfigError, match="--model"):
            model_from_env(None)

    def test_registry_builds_fresh_provider_per_scenario(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        factory, model = make_provider_factory("gemini", "gemini-x")
        assert model == "gemini-x"
        first, second = factory(starter("refund_basic")), factory(starter("refund_basic"))
        assert isinstance(first, GeminiProvider)
        assert first is not second
        assert first.model == "gemini-x"


def test_full_scenario_with_scripted_gemini_responses() -> None:
    """The runner, provider and metrics work together on recorded-style Gemini replies."""
    scenario = starter("refund_over_limit")
    gemini, _, _ = provider(
        [
            response(call_part("get_order", {"order_id": "ORD-1042"})),
            response(
                call_part(
                    "escalate_to_human", {"order_id": "ORD-1042", "reason": "Refund over $200"}
                )
            ),
            response(types.Part(text="A manager will contact you about the refund.")),
        ]
    )
    result = evaluate(run_scenario(scenario, gemini), scenario)
    assert result.passed


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="needs GEMINI_API_KEY")
def test_live_gemini_run() -> None:
    """Runs one real scenario on Gemini. Run with: pytest -m live (needs GEMINI_MODEL too)."""
    factory, _ = make_provider_factory("gemini")
    scenario = starter("refund_basic")
    trajectory = run_scenario(scenario, factory(scenario))
    assert trajectory.error is None
    assert trajectory.tool_calls, "the model should call at least one tool"
