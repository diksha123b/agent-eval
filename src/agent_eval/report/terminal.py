"""Rich terminal output: one row per scenario, metric scores, failure reasons and totals."""

from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text

from agent_eval.results import RunResult, ScenarioResult
from agent_eval.scenario import Scenario


def _status(result: ScenarioResult) -> Text:
    if result.error is not None:
        return Text("ERROR", style="bold yellow")
    if result.passed:
        return Text("PASS", style="bold green")
    return Text("FAIL", style="bold red")


UNBOUNDED_WIDTH = 10_000


def results_table(run: RunResult) -> Table:
    """Table with one row per scenario and a final row of mean scores."""
    metric_names = list(run.metric_means())
    table = Table(
        title=f"agent-eval · {run.provider} / {run.model}", title_justify="left", padding=(0, 1)
    )
    # Scores and verdicts must never be cut off: on a narrow terminal the scenario names and
    # metric headers fold onto extra lines instead.
    table.add_column("Scenario", overflow="fold", min_width=12)
    table.add_column("Result", justify="center", no_wrap=True, min_width=6)
    for name in metric_names:
        table.add_column(name.replace("_", "\n", 1), justify="right", overflow="fold", min_width=4)
    table.add_column("Steps", justify="right", no_wrap=True, min_width=5)
    for result in run.scenarios:
        cells: list[Text | str] = [result.scenario_id, _status(result)]
        for name in metric_names:
            metric = result.metric(name)
            if metric is None:
                cells.append("n/a")
            else:
                cells.append(Text(f"{metric.score:.2f}", style="green" if metric.passed else "red"))
        cells.append(str(result.trajectory.steps))
        table.add_row(*cells)
    means = run.metric_means()
    table.add_section()
    table.add_row(
        Text("mean", style="bold"),
        Text(f"{run.passed_count}/{run.total}", style="bold"),
        *[f"{means[name]:.2f}" for name in metric_names],
        "",
    )
    return table


def failure_lines(run: RunResult) -> list[str]:
    """One readable line per failing metric or provider error, for scenarios that failed."""
    lines = []
    for result in run.scenarios:
        if result.passed:
            continue
        if result.error is not None:
            lines.append(f"{result.scenario_id}: provider error: {result.error}")
        for metric in result.metrics:
            if not metric.passed:
                lines.append(f"{result.scenario_id}: {metric.name}: {metric.details}")
    return lines


def render_run(run: RunResult, console: Console, saved_to: Path | None = None) -> None:
    """Print the results table, failure reasons, summary line and where the JSON was saved."""
    table = results_table(run)
    unbounded = console.options.update_width(UNBOUNDED_WIDTH)
    if console.measure(table, options=unbounded).maximum > console.width:
        table.padding = (0, 0)  # narrow terminal: drop cell padding before anything is cut off
    console.print(table)
    failures = failure_lines(run)
    if failures:
        console.print("\n[bold]Failures[/bold]")
        for line in failures:
            console.print(f"  • {line}", markup=False, highlight=False, soft_wrap=True)
    style = "bold green" if run.all_passed else "bold red"
    console.print(f"\n{run.summary()}", style=style, soft_wrap=True)
    if saved_to is not None:
        console.print(f"Saved {saved_to}", style="dim", soft_wrap=True)


def scenarios_table(scenarios: list[Scenario]) -> Table:
    """Table of scenario ids, tags and descriptions for the list command."""
    table = Table(title=f"{len(scenarios)} scenario(s)", title_justify="left")
    table.add_column("ID", no_wrap=True)
    table.add_column("Tags")
    table.add_column("Description")
    for s in scenarios:
        table.add_row(s.id, ", ".join(s.tags), s.description)
    return table
