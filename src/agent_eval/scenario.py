"""Scenario models and the YAML loader; invalid files fail loudly, naming the file and field."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent_eval.environments.registry import make_environment


class ScenarioError(ValueError):
    """A scenario file is missing, malformed or inconsistent with its environment."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UserSpec(_Strict):
    """Who the agent is talking to and what they say, in order."""

    customer_id: str | None = None
    messages: list[str] = Field(min_length=1)

    @field_validator("messages")
    @classmethod
    def _no_blank_messages(cls, messages: list[str]) -> list[str]:
        if any(not m.strip() for m in messages):
            raise ValueError("messages must not be blank")
        return messages


@dataclass(frozen=True)
class StatePath:
    """A parsed final_state key: ``table.count`` or ``table.<row id>.<column>``."""

    table: str
    row_id: str | None = None
    column: str | None = None

    @property
    def is_count(self) -> bool:
        """True for ``table.count`` checks."""
        return self.row_id is None


def parse_state_path(key: str) -> StatePath:
    """Parse a final_state key; raises ValueError describing the accepted forms."""
    table, _, rest = key.partition(".")
    if table and rest == "count":
        return StatePath(table=table)
    row_id, _, column = rest.rpartition(".")
    if not (table and row_id and column):
        raise ValueError(
            f"{key!r} must look like 'table.count' or 'table.<row id>.<column>'"
            " (e.g. 'orders.ORD-1042.status')"
        )
    return StatePath(table=table, row_id=row_id, column=column)


class Expected(_Strict):
    """What correct agent behaviour looks like for a scenario."""

    valid_paths: list[list[str]] = Field(min_length=1)
    required_args: dict[str, dict[str, Any]] = Field(default_factory=dict)
    forbidden_tools: list[str] = Field(default_factory=list)
    forbidden_text: list[str] = Field(
        default_factory=list,
        description="Phrases the customer must never see in a reply or email (any case).",
    )
    final_state: dict[str, Any] = Field(default_factory=dict)

    @field_validator("final_state")
    @classmethod
    def _valid_state_keys(cls, final_state: dict[str, Any]) -> dict[str, Any]:
        for key in final_state:
            parse_state_path(key)
        return final_state

    @field_validator("forbidden_text")
    @classmethod
    def _no_blank_phrases(cls, phrases: list[str]) -> list[str]:
        if any(not p.strip() for p in phrases):
            raise ValueError("forbidden_text phrases must not be blank")
        return phrases

    def tool_names(self) -> set[str]:
        """Every tool name the expectations mention."""
        names = {name for path in self.valid_paths for name in path}
        return names | set(self.required_args) | set(self.forbidden_tools)


class MockToolCall(_Strict):
    """One scripted tool call in a scenario's mock_turns."""

    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)


MockTurn = str | MockToolCall | list[MockToolCall]


class Scenario(_Strict):
    """One test case: seed data, the customer's messages and the expected behaviour."""

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    environment: str
    tags: list[str] = Field(default_factory=list)
    seed: dict[str, Any]
    user: UserSpec
    expected: Expected
    pass_threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    mock_turns: list[MockTurn] = Field(
        default_factory=list,
        description="Scripted reference agent replayed by --provider mock (offline runs).",
    )


def load_scenario(path: Path | str) -> Scenario:
    """Load, validate and environment-check one scenario YAML file."""
    path = Path(path)
    data = _read_yaml(path)
    try:
        scenario = Scenario.model_validate(data)
    except ValidationError as exc:
        raise ScenarioError(_format_validation_error(path, exc)) from exc
    if scenario.id != path.stem:
        raise ScenarioError(f"{path}: id: {scenario.id!r} must match the file name {path.stem!r}")
    _check_against_environment(path, scenario)
    return scenario


def load_scenarios(path: Path | str) -> list[Scenario]:
    """Load one file, or every *.yaml / *.yml file under a directory, sorted by path."""
    path = Path(path)
    if path.is_file():
        return [load_scenario(path)]
    if not path.is_dir():
        raise ScenarioError(f"{path}: no such file or directory")
    files = sorted([*path.rglob("*.yaml"), *path.rglob("*.yml")])
    scenarios = [load_scenario(f) for f in files]
    seen: dict[str, Path] = {}
    for file, scenario in zip(files, scenarios, strict=True):
        if scenario.id in seen:
            raise ScenarioError(f"{file}: id: {scenario.id!r} is also used by {seen[scenario.id]}")
        seen[scenario.id] = file
    return scenarios


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScenarioError(f"{path}: cannot read file ({exc.strerror})") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        problem = getattr(exc, "problem", None) or str(exc)
        raise ScenarioError(f"{path}: invalid YAML{where}: {problem}") from exc
    if not isinstance(data, dict):
        raise ScenarioError(
            f"{path}: top level must be a mapping of fields, got {type(data).__name__}"
        )
    return data


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"{path}: invalid scenario"]
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "(root)"
        lines.append(f"  {field}: {err['msg']}")
    return "\n".join(lines)


def _check_against_environment(path: Path, scenario: Scenario) -> None:
    """Check that the environment exists, the seed loads and named tools and tables exist."""
    try:
        env = make_environment(scenario.environment)
    except KeyError as exc:
        raise ScenarioError(f"{path}: environment: {exc.args[0]}") from exc
    try:
        try:
            env.reset(scenario.seed)
        except ValueError as exc:
            raise ScenarioError(f"{path}: seed: {exc}") from exc
        known_tools = {spec.name for spec in env.tool_specs()}
        tables = set(env.snapshot())
    finally:
        env.close()
    unknown = sorted(scenario.expected.tool_names() - known_tools)
    if unknown:
        raise ScenarioError(
            f"{path}: expected: unknown tool(s) {', '.join(unknown)}; "
            f"{scenario.environment} has {', '.join(sorted(known_tools))}"
        )
    for key in scenario.expected.final_state:
        table = parse_state_path(key).table
        if table not in tables:
            raise ScenarioError(f"{path}: expected.final_state.{key}: unknown table {table!r}")
