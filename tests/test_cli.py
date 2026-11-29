from typer.testing import CliRunner

from agent_eval import __version__
from agent_eval.cli import app

runner = CliRunner()


def test_help_prints() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "agent-eval" in result.output or "report card" in result.output


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output
