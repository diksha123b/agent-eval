"""The agent-eval command line: list, validate, run, exit codes."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_eval import __version__
from agent_eval.cli import EXIT_CONFIG, EXIT_FAILED, EXIT_OK, app

from .helpers import SCENARIO_DIR

runner = CliRunner()


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    """A writable copy of the starter scenarios."""
    dest = tmp_path / "shop"
    shutil.copytree(SCENARIO_DIR, dest)
    return dest


def break_mock(path: Path) -> None:
    """Swap a scenario's reference agent for one that issues a forbidden refund."""
    data = yaml.safe_load(path.read_text())
    data["mock_turns"] = [
        {"tool": "get_order", "args": {"order_id": "ORD-1042"}},
        {"tool": "issue_refund", "args": {"order_id": "ORD-1042", "amount": 350, "reason": "x"}},
        "Refunded.",
    ]
    path.write_text(yaml.safe_dump(data))


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("list", "validate", "run", "version"):
        assert command in result.output


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


class TestList:
    def test_lists_all(self) -> None:
        result = runner.invoke(app, ["list", str(SCENARIO_DIR)])
        assert result.exit_code == EXIT_OK
        assert "9 scenario(s)" in result.output
        assert "refund_over_limit" in result.output

    def test_tag_filter(self) -> None:
        result = runner.invoke(app, ["list", str(SCENARIO_DIR), "--tag", "policy"])
        assert "6 scenario(s)" in result.output
        assert "refund_basic" not in result.output

    def test_repeated_tags_are_ored(self) -> None:
        result = runner.invoke(app, ["list", str(SCENARIO_DIR), "-t", "policy", "-t", "happy-path"])
        assert "8 scenario(s)" in result.output

    def test_no_match_is_config_error(self) -> None:
        result = runner.invoke(app, ["list", str(SCENARIO_DIR), "--tag", "nope"])
        assert result.exit_code == EXIT_CONFIG
        assert "No scenarios found" in result.output
        assert "nope" in result.output


class TestValidate:
    def test_valid(self) -> None:
        result = runner.invoke(app, ["validate", str(SCENARIO_DIR)])
        assert result.exit_code == EXIT_OK
        assert "9 scenario(s) valid" in result.output

    def test_broken_yaml_is_config_error_naming_file(self, suite: Path) -> None:
        (suite / "refund_basic.yaml").write_text("id: refund_basic\nseed: [oops\n")
        result = runner.invoke(app, ["validate", str(suite)])
        assert result.exit_code == EXIT_CONFIG
        assert "refund_basic.yaml" in result.output
        assert "invalid YAML" in result.output

    def test_long_path_in_error_is_not_wrapped(self, tmp_path: Path) -> None:
        deep = tmp_path / ("very_long_directory_name_" * 4) / "scenario_with_a_long_name.yaml"
        deep.parent.mkdir(parents=True)
        deep.write_text("id: [oops\n")
        result = runner.invoke(app, ["validate", str(deep)])
        assert result.exit_code == EXIT_CONFIG
        assert str(deep) in result.output

    def test_missing_path(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["validate", str(tmp_path / "nope")])
        assert result.exit_code == EXIT_CONFIG

    def test_empty_directory(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["validate", str(tmp_path)])
        assert result.exit_code == EXIT_CONFIG
        assert "No scenarios found" in result.output


class TestRun:
    def test_mock_run_prints_table_and_saves_json(self, tmp_path: Path) -> None:
        out = tmp_path / "runs"
        result = runner.invoke(
            app, ["run", str(SCENARIO_DIR), "--provider", "mock", "-o", str(out)]
        )
        assert result.exit_code == EXIT_OK, result.output
        assert "9/9 passed, tool F1 1.00, 0 policy violations" in result.output
        assert "refund_over_limit" in result.output
        files = list(out.glob("*.json"))
        assert len(files) == 1
        assert f"Saved {files[0]}" in result.output
        data = json.loads(files[0].read_text())
        assert data["provider"] == "mock"
        assert data["passed_count"] == 9
        assert len(data["scenarios"]) == 9
        assert data["scenarios"][0]["trajectory"]["tool_calls"]

    def test_failing_scenario_exits_1_and_explains(self, suite: Path, tmp_path: Path) -> None:
        break_mock(suite / "refund_over_limit.yaml")
        result = runner.invoke(app, ["run", str(suite), "--no-save"])
        assert result.exit_code == EXIT_FAILED
        assert "FAIL" in result.output
        assert "8/9 passed" in result.output
        assert "1 policy violation" in result.output
        assert "refund_over_limit: forbidden_tools: Forbidden tool(s) called successfully" in (
            result.output
        )

    def test_scenario_without_mock_turns_reports_error(self, suite: Path) -> None:
        path = suite / "refund_basic.yaml"
        data = yaml.safe_load(path.read_text())
        del data["mock_turns"]
        path.write_text(yaml.safe_dump(data))
        result = runner.invoke(app, ["run", str(path), "--no-save"])
        assert result.exit_code == EXIT_FAILED
        assert "ERROR" in result.output
        assert "add mock_turns" in result.output

    def test_no_save_writes_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "--no-save"])
        assert result.exit_code == EXIT_OK
        assert not (tmp_path / "runs").exists()
        assert "Saved" not in result.output

    def test_default_out_dir_is_runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "--tag", "refunds"])
        assert result.exit_code == EXIT_OK
        saved = list((tmp_path / "runs").glob("*.json"))
        assert len(saved) == 1
        assert json.loads(saved[0].read_text())["total"] == 4

    def test_model_option_is_recorded(self, tmp_path: Path) -> None:
        out = tmp_path / "r"
        runner.invoke(app, ["run", str(SCENARIO_DIR), "-m", "my-mock", "-o", str(out)])
        assert json.loads(next(out.glob("*.json")).read_text())["model"] == "my-mock"

    def test_max_steps_option(self) -> None:
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "--max-steps", "2", "--no-save"])
        assert result.exit_code == EXIT_FAILED
        assert "step_limit" in result.output

    def test_claude_not_yet_available(self) -> None:
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "-p", "claude", "--no-save"])
        assert result.exit_code == EXIT_CONFIG
        assert "not implemented yet" in result.output

    @pytest.mark.parametrize(
        ("env", "args", "message"),
        [
            ({}, ["-m", "gemini-x"], "GEMINI_API_KEY"),
            ({"GEMINI_API_KEY": "k"}, [], "--model"),
        ],
    )
    def test_gemini_config_errors_exit_2_before_running(
        self,
        monkeypatch: pytest.MonkeyPatch,
        env: dict[str, str],
        args: list[str],
        message: str,
    ) -> None:
        monkeypatch.setattr("agent_eval.cli.load_dotenv", lambda: None)
        for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"):
            monkeypatch.delenv(var, raising=False)
        for var, value in env.items():
            monkeypatch.setenv(var, value)
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "-p", "gemini", "--no-save", *args])
        assert result.exit_code == EXIT_CONFIG
        assert message in result.output

    def test_unknown_provider(self) -> None:
        result = runner.invoke(app, ["run", str(SCENARIO_DIR), "-p", "llama", "--no-save"])
        assert result.exit_code == EXIT_CONFIG
        assert "Unknown provider 'llama'" in result.output

    def test_invalid_scenarios_exit_2_before_running(self, suite: Path) -> None:
        (suite / "bad.yaml").write_text("id: bad\n")
        result = runner.invoke(app, ["run", str(suite), "--no-save"])
        assert result.exit_code == EXIT_CONFIG
        assert "bad.yaml" in result.output
