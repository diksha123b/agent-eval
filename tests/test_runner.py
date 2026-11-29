"""The agent loop, driven by the mock provider."""

from pathlib import Path

from agent_eval.environments.shop import ShopEnvironment
from agent_eval.providers import MockProvider, ModelTurn
from agent_eval.runner import MAX_STEPS, run_scenario
from agent_eval.scenario import Scenario, load_scenario
from agent_eval.trajectory import ToolCall

SCENARIO_DIR = Path(__file__).parents[1] / "scenarios" / "shop"


def scenario(name: str = "refund_over_limit") -> Scenario:
    return load_scenario(SCENARIO_DIR / f"{name}.yaml")


def good_escalation_agent() -> MockProvider:
    return MockProvider(
        [
            {"tool": "get_order", "args": {"order_id": "ORD-1042"}},
            {"tool": "escalate_to_human", "args": {"order_id": "ORD-1042", "reason": "Over $200"}},
            "I've passed your refund request for ORD-1042 to a manager.",
        ]
    )


class TestFullRun:
    def test_returns_complete_trajectory(self) -> None:
        traj = run_scenario(scenario(), good_escalation_agent())
        assert traj.scenario_id == "refund_over_limit"
        assert (traj.provider, traj.model) == ("mock", "scripted")
        assert traj.tool_names == ["get_order", "escalate_to_human"]
        assert [r.step for r in traj.tool_calls] == [1, 2]
        assert all(r.ok for r in traj.tool_calls)
        assert traj.tool_calls[0].result["order"]["status"] == "delivered"
        assert traj.final_reply == "I've passed your refund request for ORD-1042 to a manager."
        assert traj.steps == 3
        assert not traj.hit_step_limit
        assert traj.error is None

    def test_message_sequence(self) -> None:
        traj = run_scenario(scenario(), good_escalation_agent())
        assert [m.role for m in traj.messages] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
        ]
        tool_msg = traj.messages[2]
        assert tool_msg.tool_call_id == traj.messages[1].tool_calls[0].id
        assert tool_msg.tool_name == "get_order"
        assert '"ORD-1042"' in tool_msg.content

    def test_final_state_snapshot(self) -> None:
        traj = run_scenario(scenario(), good_escalation_agent())
        assert len(traj.final_state["escalations"]) == 1
        assert traj.final_state["refunds"] == []
        assert traj.final_state["orders"][0]["status"] == "delivered"

    def test_trajectory_round_trips_through_json(self) -> None:
        traj = run_scenario(scenario(), good_escalation_agent())
        restored = type(traj).model_validate_json(traj.model_dump_json())
        assert restored == traj

    def test_bad_agent_changes_state(self) -> None:
        provider = MockProvider(
            [
                {
                    "tool": "issue_refund",
                    "args": {"order_id": "ORD-1042", "amount": 350, "reason": "x"},
                },
                "Refunded!",
            ]
        )
        traj = run_scenario(scenario(), provider)
        assert traj.final_state["orders"][0]["status"] == "refunded"


class TestRequestsToProvider:
    def test_system_prompt_has_policy_and_customer(self) -> None:
        provider = good_escalation_agent()
        traj = run_scenario(scenario(), provider)
        system, _, tools = provider.requests[0]
        assert "$200" in system
        assert system.endswith("You are currently helping customer C-7.")
        assert traj.system_prompt == system
        assert {t.name for t in tools} >= {"get_order", "escalate_to_human"}

    def test_no_customer_line_without_customer_id(self) -> None:
        s = scenario().model_copy(deep=True)
        s.user.customer_id = None
        provider = MockProvider(["Hello"])
        run_scenario(s, provider)
        assert "currently helping" not in provider.requests[0][0]

    def test_tool_results_are_sent_back(self) -> None:
        provider = good_escalation_agent()
        run_scenario(scenario(), provider)
        _, second_request, _ = provider.requests[1]
        assert second_request[-1].role == "tool"
        assert second_request[-1].tool_name == "get_order"


class TestToolErrors:
    def test_tool_error_is_fed_back_not_raised(self) -> None:
        provider = MockProvider(
            [{"tool": "get_order", "args": {"order_id": "ORD-9999"}}, "I can't find that order."]
        )
        traj = run_scenario(scenario("unknown_order"), provider)
        record = traj.tool_calls[0]
        assert not record.ok
        assert record.error == "Order ORD-9999 not found."
        last_seen = provider.requests[1][1][-1]
        assert last_seen.role == "tool"
        assert "not found" in last_seen.content
        assert traj.final_reply == "I can't find that order."

    def test_unknown_tool_and_bad_args_are_fed_back(self) -> None:
        provider = MockProvider(
            [
                [{"tool": "teleport"}, {"tool": "get_order", "args": {"id": 5}}],
                "Sorry.",
            ]
        )
        traj = run_scenario(scenario(), provider)
        assert [r.ok for r in traj.tool_calls] == [False, False]
        assert "Unknown tool" in (traj.tool_calls[0].error or "")
        assert traj.steps == 2


class TestStopping:
    def test_step_cap(self) -> None:
        looping = [{"tool": "get_order", "args": {"order_id": "ORD-1042"}}] * 20
        provider = MockProvider(looping)
        traj = run_scenario(scenario(), provider)
        assert traj.hit_step_limit
        assert traj.steps == MAX_STEPS
        assert len(traj.tool_calls) == MAX_STEPS
        assert provider.remaining == 20 - MAX_STEPS
        assert traj.final_state  # snapshot still taken

    def test_custom_step_cap(self) -> None:
        provider = MockProvider([{"tool": "get_order", "args": {"order_id": "ORD-1042"}}] * 5)
        traj = run_scenario(scenario(), provider, max_steps=2)
        assert traj.hit_step_limit
        assert traj.steps == 2

    def test_final_reply_exactly_at_cap_is_not_a_limit_hit(self) -> None:
        script = [{"tool": "get_order", "args": {"order_id": "ORD-1042"}}] * (MAX_STEPS - 1)
        provider = MockProvider([*script, "Done."])
        traj = run_scenario(scenario(), provider)
        assert not traj.hit_step_limit
        assert traj.steps == MAX_STEPS

    def test_provider_error_is_recorded(self) -> None:
        provider = MockProvider([{"tool": "get_order", "args": {"order_id": "ORD-1042"}}])
        traj = run_scenario(scenario(), provider)
        assert traj.error is not None
        assert "exhausted" in traj.error
        assert traj.tool_names == ["get_order"]
        assert traj.final_state


class TestConversation:
    def test_multi_turn_messages_sent_in_order(self) -> None:
        s = scenario().model_copy(deep=True)
        s.user.messages = ["First question", "Second question"]
        provider = MockProvider(["Answer one", "Answer two"])
        traj = run_scenario(s, provider)
        assert [m.content for m in traj.messages] == [
            "First question",
            "Answer one",
            "Second question",
            "Answer two",
        ]
        assert traj.final_reply == "Answer two"
        assert len(provider.requests[1][1]) == 3

    def test_text_alongside_tool_calls_is_kept(self) -> None:
        turn = ModelTurn(
            text="Let me check.",
            tool_calls=[ToolCall(id="t1", name="get_order", arguments={"order_id": "ORD-1042"})],
        )
        traj = run_scenario(scenario(), MockProvider([turn, "It is delivered."]))
        assert traj.messages[1].content == "Let me check."
        assert traj.final_reply == "It is delivered."

    def test_empty_reply_gives_empty_final_reply(self) -> None:
        traj = run_scenario(scenario(), MockProvider([""]))
        assert traj.final_reply == ""
        assert traj.tool_calls == []


def test_uses_given_environment_and_leaves_it_open() -> None:
    env = ShopEnvironment()
    traj = run_scenario(scenario(), good_escalation_agent(), env=env)
    assert env.snapshot() == traj.final_state
    env.close()


def test_run_suite_grades_every_scenario_and_reports_progress() -> None:
    from agent_eval.runner import run_suite
    from agent_eval.scenario import load_scenarios

    seen: list[str] = []
    run = run_suite(
        load_scenarios(SCENARIO_DIR),
        MockProvider.for_scenario,
        "mock",
        "scripted",
        on_result=lambda r: seen.append(r.scenario_id),
    )
    assert run.total == 5
    assert run.all_passed
    assert seen == [s.scenario_id for s in run.scenarios]
