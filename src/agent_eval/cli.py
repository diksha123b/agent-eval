"""Command-line interface for agent-eval."""

import typer
from rich.console import Console

from agent_eval import __version__

app = typer.Typer(
    name="agent-eval",
    help="Give tool-using AI agents an automated exam and a report card.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed agent-eval version."""
    console.print(f"agent-eval {__version__}")


@app.callback()
def main() -> None:
    """Give tool-using AI agents an automated exam and a report card."""
