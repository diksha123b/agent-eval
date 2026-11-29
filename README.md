# agent-eval

An automated exam and report card for tool-using AI agents.

You write test scenarios once in YAML. agent-eval runs the agent on each scenario
inside a fake, isolated environment, records every tool call, grades the behaviour,
and prints a report such as "47/50 passed, tool F1 0.92, 2 policy violations".

> **Status:** early development. Phase 0 (setup) and Phase 1 (ShopBot environment) are done.
> The scenario runner, metrics and CLI commands are next.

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

## License

MIT
