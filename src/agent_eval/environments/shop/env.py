"""ShopBot: a fake online-shop support environment backed by in-memory SQLite."""

import sqlite3
from datetime import UTC, datetime
from importlib import resources
from typing import Any

from pydantic import ValidationError

from agent_eval.environments.base import ToolSpec
from agent_eval.environments.shop import db
from agent_eval.environments.shop.tools import TOOLS, Clock, ToolResult


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _format_validation_error(tool: str, exc: ValidationError) -> str:
    problems = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "arguments"
        problems.append(f"{field}: {err['msg']}")
    return f"Invalid arguments for {tool}: " + "; ".join(problems)


class ShopEnvironment:
    """ShopBot environment; owns its own database connection, fresh on every reset()."""

    name = "shop"

    def __init__(self, clock: Clock | None = None) -> None:
        """Create an empty shop; pass a clock to get deterministic created_at timestamps."""
        self._clock: Clock = clock or _utc_now
        self._conn: sqlite3.Connection = db.connect()

    def reset(self, seed: dict[str, Any]) -> None:
        """Replace the database with a fresh one holding only the given seed rows.

        Raises ValueError naming the bad field when the seed is invalid; this is a
        scenario configuration error, not an agent mistake.
        """
        try:
            parsed = db.ShopSeed.model_validate(seed)
        except ValidationError as exc:
            raise ValueError(f"Invalid shop seed: {exc}") from exc
        fresh = db.connect()
        try:
            db.seed_database(fresh, parsed)
        except (sqlite3.Error, ValueError) as exc:
            fresh.close()
            raise ValueError(f"Invalid shop seed: {exc}") from exc
        self._conn.close()
        self._conn = fresh

    def tool_specs(self) -> list[ToolSpec]:
        """Return specs for all ShopBot tools."""
        return [tool.spec() for tool in TOOLS.values()]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Validate the arguments and run the named tool; errors come back as {"error": ...}."""
        tool = TOOLS.get(name)
        if tool is None:
            return {"error": f"Unknown tool {name!r}. Available tools: {', '.join(TOOLS)}."}
        if not isinstance(args, dict):
            return {"error": f"Arguments for {name} must be a JSON object."}
        try:
            parsed = tool.args_model.model_validate(args)
        except ValidationError as exc:
            return {"error": _format_validation_error(name, exc)}
        try:
            return tool.func(self._conn, parsed, self._clock)
        except sqlite3.Error as exc:
            return {"error": f"{name} failed: {exc}"}

    def snapshot(self) -> dict[str, Any]:
        """Return every table as a list of row dicts."""
        return dict(db.dump_tables(self._conn))

    def system_prompt(self) -> str:
        """Return the ShopBot policy text from policy.md."""
        return (
            resources.files("agent_eval.environments.shop")
            .joinpath("policy.md")
            .read_text(encoding="utf-8")
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
