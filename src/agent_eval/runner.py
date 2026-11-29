"""The agent loop: send the conversation to a provider, execute its tool calls, repeat."""

import json
from collections.abc import Callable, Sequence

from agent_eval.environments.base import Environment, ToolSpec
from agent_eval.environments.registry import make_environment
from agent_eval.providers.base import ModelTurn, Provider, ProviderError
from agent_eval.results import RunResult, ScenarioResult, evaluate
from agent_eval.scenario import Scenario
from agent_eval.trajectory import Message, ToolCallRecord, Trajectory

MAX_STEPS = 10


def build_system_prompt(env: Environment, scenario: Scenario) -> str:
    """The environment's policy, plus who the agent is currently talking to."""
    prompt = env.system_prompt().rstrip()
    if scenario.user.customer_id:
        prompt += f"\n\nYou are currently helping customer {scenario.user.customer_id}."
    return prompt


def run_scenario(
    scenario: Scenario,
    provider: Provider,
    env: Environment | None = None,
    max_steps: int = MAX_STEPS,
) -> Trajectory:
    """Run one scenario in a freshly seeded environment and return the full trajectory.

    A step is one provider call. Customer messages are sent in order; each is answered
    when the model replies without tool calls. Tool errors are fed back to the model.
    The run stops early at ``max_steps`` or on a ProviderError (recorded, not raised).
    """
    owns_env = env is None
    env = env if env is not None else make_environment(scenario.environment)
    try:
        env.reset(scenario.seed)
        traj = Trajectory(
            scenario_id=scenario.id,
            provider=provider.name,
            model=provider.model,
            system_prompt=build_system_prompt(env, scenario),
        )
        tools = env.tool_specs()
        for user_text in scenario.user.messages:
            traj.messages.append(Message(role="user", content=user_text))
            if not _answer_user(traj, provider, env, tools, max_steps):
                break
        traj.final_state = env.snapshot()
        return traj
    finally:
        if owns_env:
            env.close()


def _answer_user(
    traj: Trajectory,
    provider: Provider,
    env: Environment,
    tools: list[ToolSpec],
    max_steps: int,
) -> bool:
    """Loop until the model gives a final reply; False if the run must stop."""
    while True:
        if traj.steps >= max_steps:
            traj.hit_step_limit = True
            return False
        traj.steps += 1
        try:
            turn = provider.chat(traj.system_prompt, traj.messages, tools)
        except ProviderError as exc:
            traj.error = str(exc)
            return False
        _record_turn(traj, turn)
        if not turn.tool_calls:
            return True
        _execute_tool_calls(traj, env, turn)


def _record_turn(traj: Trajectory, turn: ModelTurn) -> None:
    traj.messages.append(
        Message(role="assistant", content=turn.text, tool_calls=list(turn.tool_calls))
    )
    if turn.text:
        traj.final_reply = turn.text


def _execute_tool_calls(traj: Trajectory, env: Environment, turn: ModelTurn) -> None:
    for call in turn.tool_calls:
        result = env.call(call.name, dict(call.arguments))
        traj.tool_calls.append(ToolCallRecord(step=traj.steps, call=call, result=result))
        traj.messages.append(
            Message(
                role="tool",
                content=json.dumps(result, sort_keys=True),
                tool_call_id=call.id,
                tool_name=call.name,
            )
        )


def run_suite(
    scenarios: Sequence[Scenario],
    provider_for: Callable[[Scenario], Provider],
    provider: str,
    model: str,
    max_steps: int = MAX_STEPS,
    on_result: Callable[[ScenarioResult], None] | None = None,
) -> RunResult:
    """Run and grade every scenario, each with a fresh environment and provider."""
    run = RunResult(provider=provider, model=model)
    for scenario in scenarios:
        trajectory = run_scenario(scenario, provider_for(scenario), max_steps=max_steps)
        result = evaluate(trajectory, scenario)
        run.scenarios.append(result)
        if on_result is not None:
            on_result(result)
    return run
