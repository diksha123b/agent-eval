"""Save and load runs as JSON, the source for every other report."""

from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from agent_eval.results import RunResult


class ReportError(ValueError):
    """A saved run file is missing or not a valid agent-eval run."""


def run_filename(when: datetime) -> str:
    """File name for a run started at ``when``, e.g. 2026-12-01_153012.json."""
    return when.strftime("%Y-%m-%d_%H%M%S") + ".json"


def save_run(run: RunResult, out_dir: Path | str, when: datetime | None = None) -> Path:
    """Write the run to ``out_dir/<timestamp>.json`` without overwriting; return the path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = run_filename(when or datetime.now()).removesuffix(".json")
    path = out / f"{stem}.json"
    counter = 1
    while path.exists():
        counter += 1
        path = out / f"{stem}_{counter}.json"
    path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_run(path: Path | str) -> RunResult:
    """Read a saved run; raises ReportError naming the file on any problem."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReportError(f"{path}: cannot read file ({exc.strerror})") from exc
    try:
        return RunResult.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"]) or "(root)"
        raise ReportError(f"{path}: not a valid agent-eval run ({field}: {first['msg']})") from exc
