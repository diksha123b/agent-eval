"""Command-line interface for agent-eval.

Exit codes: 0 when every scenario passes, 1 when any fails, 2 on configuration errors.
"""

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console

from agent_eval import __version__
from agent_eval.providers.base import ProviderConfigError
from agent_eval.providers.registry import PROVIDERS, make_provider_factory
from agent_eval.report.json_report import save_run
from agent_eval.report.terminal import render_run, scenarios_table
from agent_eval.runner import MAX_STEPS, run_suite
from agent_eval.scenario import Scenario, ScenarioError, load_scenarios

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2

app = typer.Typer(
    name="agent-eval",
    help="Give tool-using AI agents an automated exam and a report card.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

PathArg = Annotated[
    Path, typer.Argument(help="A scenario YAML file or a directory of them.", show_default=False)
]
TagOpt = Annotated[
    list[str] | None,
    typer.Option("--tag", "-t", help="Only scenarios with this tag (repeatable)."),
]


def _fail_config(message: str) -> typer.Exit:
    err_console.print(f"[bold red]Error:[/bold red] {message}", highlight=False, soft_wrap=True)
    return typer.Exit(EXIT_CONFIG)


def _load(path: Path, tags: list[str] | None) -> list[Scenario]:
    """Load scenarios and apply the tag filter; configuration problems exit with code 2."""
    try:
        scenarios = load_scenarios(path)
    except ScenarioError as exc:
        raise _fail_config(str(exc)) from exc
    if tags:
        wanted = set(tags)
        scenarios = [s for s in scenarios if wanted & set(s.tags)]
    if not scenarios:
        suffix = f" with tag(s) {', '.join(tags)}" if tags else ""
        raise _fail_config(f"No scenarios found in {path}{suffix}.")
    return scenarios


@app.command("list")
def list_scenarios(path: PathArg, tag: TagOpt = None) -> None:
    """Show scenarios with their tags and descriptions."""
    console.print(scenarios_table(_load(path, tag)))


@app.command()
def validate(path: PathArg) -> None:
    """Check scenario files without running anything."""
    scenarios = _load(path, None)
    console.print(f"[green]✓[/green] {len(scenarios)} scenario(s) valid in {path}")


@app.command()
def run(
    path: PathArg,
    provider: Annotated[
        str, typer.Option("--provider", "-p", help=f"One of: {', '.join(PROVIDERS)}.")
    ] = "mock",
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Model name passed to the provider.")
    ] = None,
    tag: TagOpt = None,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", "-o", help="Where to save the JSON run file.")
    ] = Path("runs"),
    save: Annotated[bool, typer.Option("--save/--no-save", help="Save the JSON run file.")] = True,
    max_steps: Annotated[
        int, typer.Option("--max-steps", min=1, help="Model calls allowed per scenario.")
    ] = MAX_STEPS,
) -> None:
    """Run scenarios against a provider, print a report and save it as JSON."""
    load_dotenv()
    scenarios = _load(path, tag)
    try:
        provider_for, model_name = make_provider_factory(provider, model)
    except ProviderConfigError as exc:
        raise _fail_config(str(exc)) from exc
    with console.status(f"Running {len(scenarios)} scenario(s) with {provider}…"):
        result = run_suite(scenarios, provider_for, provider, model_name, max_steps=max_steps)
    saved_to = save_run(result, out_dir) if save else None
    render_run(result, console, saved_to)
    raise typer.Exit(EXIT_OK if result.all_passed else EXIT_FAILED)


@app.command()
def version() -> None:
    """Print the installed agent-eval version."""
    console.print(f"agent-eval {__version__}")


@app.callback()
def main() -> None:
    """Give tool-using AI agents an automated exam and a report card."""
