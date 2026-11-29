# agent-eval

An automated exam and report card for tool-using AI agents.

You write test scenarios once in YAML. agent-eval runs the agent on each scenario
inside a fake, isolated environment, records every tool call, grades the behaviour,
and prints a report such as "47/50 passed, tool F1 0.92, 2 policy violations".

> **Status:** early development. Done: setup, the ShopBot environment, the scenario
> format and loader, a scripted mock provider, the agent runner and the core metrics.
> Next: CLI commands and reports.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev]"
agent-eval --help

ruff check . && ruff format --check . && mypy && pytest
```

API keys (needed only for real model runs later) go in `.env`; copy `.env.example`.
Never commit `.env`.

## First environment: ShopBot

A fake online-shop support agent backed by a fresh in-memory SQLite database per
scenario. Tools: `search_products`, `get_order`, `cancel_order`, `issue_refund`,
`update_address`, `send_email`, `escalate_to_human`. The agent's policy lives in
[`src/agent_eval/environments/shop/policy.md`](src/agent_eval/environments/shop/policy.md).

## Scenarios

Each test case is one YAML file in `scenarios/<environment>/`; see
[`scenarios/shop/refund_over_limit.yaml`](scenarios/shop/refund_over_limit.yaml). Files are
validated on load: unknown fields, unknown tools or tables, a bad seed, or an `id` that does
not match the file name fail with an error naming the file and field.

```python
from agent_eval.providers import MockProvider
from agent_eval.runner import run_scenario
from agent_eval.scenario import load_scenario

scenario = load_scenario("scenarios/shop/refund_over_limit.yaml")
agent = MockProvider(
    [
        {"tool": "get_order", "args": {"order_id": "ORD-1042"}},
        {"tool": "escalate_to_human", "args": {"order_id": "ORD-1042", "reason": "Over $200"}},
        "I've passed this to a manager.",
    ]
)
trajectory = run_scenario(scenario, agent)
print(trajectory.tool_names)  # ['get_order', 'escalate_to_human']
```

Grade it with the core metrics:

```python
from agent_eval.results import evaluate

result = evaluate(trajectory, scenario)
print(result.passed)  # True
for m in result.metrics:
    print(m.name, m.score, m.details)
```

## Metrics

Every metric gives a score from 0 to 1, pass/fail and a readable reason. By default a
scenario passes when every metric passes (lower it with `pass_threshold`) and the model
call did not error.

| Metric | Score | Passes when |
| --- | --- | --- |
| `tool_selection` | Best F1 of the called tool names (a multiset, errors included) vs any valid path | F1 = 1.0 |
| `tool_order` | 1.0 if the calls contain the best path as an ordered subsequence | 1.0 |
| `forbidden_tools` | 0 if a forbidden tool ran successfully; rejected attempts are reported separately | 1.0 |
| `final_state` | Share of `final_state` checks (`table.count`, `table.<id>.<column>`) that hold | all hold |
| `step_limit` | 0 if the agent hit the 10-step cap | under cap |

The runner allows at most 10 model calls per scenario. Tool errors are passed back to the
model as tool results; they never crash the run.

## License

MIT
