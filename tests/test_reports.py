"""JSON and terminal reports."""

from datetime import datetime
from pathlib import Path

import pytest
from rich.console import Console

from agent_eval.providers import MockProvider
from agent_eval.report.json_report import ReportError, load_run, run_filename, save_run
from agent_eval.report.terminal import failure_lines, render_run, results_table, scenarios_table
from agent_eval.results import RunResult
from agent_eval.runner import run_suite
from agent_eval.scenario import load_scenarios

from .helpers import SCENARIO_DIR

WHEN = datetime(2026, 12, 1, 15, 30, 12)


def mock_run(bad: bool = False, error: bool = False) -> RunResult:
    def provider_for(scenario):  # type: ignore[no-untyped-def]
        if error and scenario.id == "unknown_order":
            return MockProvider([])
        if bad and scenario.id == "refund_over_limit":
            return MockProvider(
                [
                    {
                        "tool": "issue_refund",
                        "args": {"order_id": "ORD-1042", "amount": 350, "reason": "x"},
                    },
                    "ok",
                ]
            )
        return MockProvider.for_scenario(scenario)

    return run_suite(load_scenarios(SCENARIO_DIR), provider_for, "mock", "scripted")


def render(run: RunResult, saved_to: Path | None = None) -> str:
    console = Console(record=True, width=160)
    render_run(run, console, saved_to)
    return console.export_text()


class TestJson:
    def test_filename(self) -> None:
        assert run_filename(WHEN) == "2026-12-01_153012.json"

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        run = mock_run()
        path = save_run(run, tmp_path / "runs", when=WHEN)
        assert path == tmp_path / "runs" / "2026-12-01_153012.json"
        loaded = load_run(path)
        assert loaded == run
        assert loaded.scenarios[0].trajectory.tool_calls

    def test_does_not_overwrite(self, tmp_path: Path) -> None:
        run = mock_run()
        first = save_run(run, tmp_path, when=WHEN)
        second = save_run(run, tmp_path, when=WHEN)
        third = save_run(run, tmp_path, when=WHEN)
        assert first.name == "2026-12-01_153012.json"
        assert second.name == "2026-12-01_153012_2.json"
        assert third.name == "2026-12-01_153012_3.json"

    def test_json_has_summary_fields(self, tmp_path: Path) -> None:
        import json

        data = json.loads(save_run(mock_run(bad=True), tmp_path).read_text())
        assert (data["total"], data["passed_count"]) == (9, 8)
        assert data["agent_eval_version"]
        assert [s["passed"] for s in data["scenarios"]].count(False) == 1

    def test_load_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ReportError, match="cannot read"):
            load_run(tmp_path / "nope.json")

    def test_load_invalid_file_names_it(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text('{"provider": "mock"}')
        with pytest.raises(ReportError, match=r"bad\.json: not a valid agent-eval run \(model"):
            load_run(path)


class TestTerminal:
    def test_all_pass(self) -> None:
        text = render(mock_run(), saved_to=Path("runs/x.json"))
        assert "agent-eval · mock / scripted" in text
        assert text.count("PASS") == 9
        assert "9/9" in text
        assert "Failures" not in text
        assert "9/9 passed, tool F1 1.00, 0 policy violations" in text
        assert "Saved runs/x.json" in text

    def test_failures_listed(self) -> None:
        text = render(mock_run(bad=True, error=True))
        assert "FAIL" in text
        assert "ERROR" in text
        assert "Failures" in text
        assert "refund_over_limit: forbidden_tools: Forbidden tool(s) called successfully" in text
        assert "unknown_order: provider error: Mock script is empty" in text
        assert "Saved" not in text

    def test_failure_lines_only_for_failed_scenarios(self) -> None:
        lines = failure_lines(mock_run(bad=True))
        assert lines
        assert all(line.startswith("refund_over_limit:") for line in lines)

    def test_table_has_metric_columns_and_mean_row(self) -> None:
        table = results_table(mock_run())
        headers = [str(c.header) for c in table.columns]
        assert headers[:2] == ["Scenario", "Result"]
        assert "tool\nselection" in headers
        assert headers[-1] == "Steps"
        assert table.row_count == 10

    def test_missing_metric_shows_na(self) -> None:
        run = mock_run()
        run.scenarios[0].metrics = run.scenarios[0].metrics[:-1]
        console = Console(record=True, width=160)
        console.print(results_table(run))
        assert "n/a" in console.export_text()

    def test_scenarios_table(self) -> None:
        console = Console(record=True, width=160)
        console.print(scenarios_table(load_scenarios(SCENARIO_DIR)))
        text = console.export_text()
        assert "9 scenario(s)" in text
        assert "policy, refunds" in text
