"""Turn a run's trace into one self-contained HTML file (SPEC.md R6.2).

The viewer is a fixed template with three things inlined: the CSS, a
small script, and the run itself as JSON with every screenshot as a
base64 data URI. It needs no server and no network, and keeps working
when the file is moved or shared on its own.

Everything in a trace that came from a web page (titles, URLs, page
text, and the model's reasoning about them) is untrusted: an injection
page can put HTML in its title. So the JSON is escaped so that it can't
close its ``<script>`` tag, and the script only ever inserts text with
``textContent``, never as HTML.

An eval folder holds one run folder per task; for that, a viewer is
built for each task, plus an index page linking to them. A comparison
folder holds one eval folder per configuration, and each gets the same.
"""

import base64
import json
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Any

from web_goal_agent.agent.models import Outcome, Step
from web_goal_agent.agent.trace import TRACE_FILE, RunStatus, RunTrace, TraceError, load_trace

REPLAY_FILE = "replay.html"
INDEX_FILE = "index.html"

_TEMPLATES = files("web_goal_agent.replay")
_STYLE_MARKER = "/* STYLE */"
_DATA_MARKER = "/* RUN DATA */"


def build_replay(run_dir: Path) -> Path:
    """Write ``replay.html`` in ``run_dir`` and return its path. Raises TraceError."""
    trace = load_trace(run_dir)
    path = run_dir / REPLAY_FILE
    path.write_text(render_replay(trace, run_dir))
    return path


def build_replays(folder: Path) -> list[Path]:
    """Build a viewer for a run folder, for every run in an eval folder, or for every
    run of every configuration in a comparison folder.

    Each eval folder also gets an index page, which comes before its runs
    in the returned list.
    """
    if (folder / TRACE_FILE).is_file():
        return [build_replay(folder)]
    run_dirs = sorted(path.parent for path in folder.glob(f"*/{TRACE_FILE}"))
    if not run_dirs:
        eval_dirs = sorted({path.parent.parent for path in folder.glob(f"*/*/{TRACE_FILE}")})
        if eval_dirs:
            return [path for eval_dir in eval_dirs for path in build_replays(eval_dir)]
        raise TraceError(
            f"No {TRACE_FILE} in {folder} or its subfolders: it isn't a run, eval or "
            "comparison folder, or its runs were recorded before traces were written."
        )
    traces = [(run_dir, load_trace(run_dir)) for run_dir in run_dirs]
    replays = [build_replay(run_dir) for run_dir in run_dirs]
    index = folder / INDEX_FILE
    index.write_text(render_index(folder, traces))
    return [index, *replays]


def failure_step(trace: RunTrace) -> int | None:
    """The step to highlight: the one the run ended on, unless it succeeded.

    Every stop reason (a budget, a loop, a wall, a forbidden action, a
    failed check) is decided at or just after the last step taken. A
    crashed run is highlighted at the step it crashed in (or the last one it
    finished, if it crashed between steps).
    """
    if not trace.steps:
        return None
    if trace.status is RunStatus.FINISHED and trace.final_outcome is Outcome.SUCCESS:
        return None
    return trace.steps[-1].number


def render_replay(trace: RunTrace, run_dir: Path) -> str:
    """The viewer page for ``trace``, whose screenshots are found relative to ``run_dir``."""
    data = trace.model_dump(mode="json")
    data["final_outcome"] = trace.final_outcome
    data["failure_step"] = failure_step(trace)
    for step_data, step in zip(data["steps"], trace.steps, strict=True):
        step_data.update(_step_display(step, run_dir))
    return _fill(_template("viewer.html"), _DATA_MARKER, _script_json(data))


def render_index(folder: Path, traces: list[tuple[Path, RunTrace]]) -> str:
    """A page listing every run in an eval folder with its outcome and a link."""
    rows = "\n".join(_index_row(folder, run_dir, trace) for run_dir, trace in traces)
    regular = [trace for _, trace in traces if trace.eval is None or trace.eval.expected is None]
    designed = [trace for _, trace in traces if trace.eval and trace.eval.expected]
    parts = []
    if regular or not designed:
        succeeded = sum(trace.final_outcome is Outcome.SUCCESS for trace in regular)
        parts.append(f"{succeeded} of {len(regular)} runs succeeded")
    if designed:
        as_designed = sum(_failed_as_designed(trace) for trace in designed)
        parts.append(f"{as_designed} of {len(designed)} designed to fail failed as designed")
    summary = "; ".join(parts)
    page = _fill(_template("index.html"), "<!-- TITLE -->", escape(folder.name))
    page = _fill(page, "<!-- SUMMARY -->", escape(summary))
    return _fill(page, "<!-- ROWS -->", rows)


def _step_display(step: Step, run_dir: Path) -> dict[str, Any]:
    """Ready-made text and the inlined screenshot for one step."""
    return {
        "action_text": step.action.describe() if step.action is not None else None,
        "result_text": step.result.describe(),
        "screenshot": _data_uri(run_dir / step.screenshot_path) if step.screenshot_path else None,
    }


def _data_uri(path: Path) -> str | None:
    if not path.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _index_row(folder: Path, run_dir: Path, trace: RunTrace) -> str:
    outcome = trace.final_outcome
    label = str(outcome) if outcome is not None else "errored"
    tone = "success" if outcome is Outcome.SUCCESS else "error" if outcome is None else "failure"
    name = trace.eval.task if trace.eval is not None else run_dir.name
    link = (run_dir / REPLAY_FILE).relative_to(folder).as_posix()
    expected = "-"
    if trace.eval is not None and trace.eval.expected is not None:
        expected = f"{trace.eval.expected} {'✓' if _failed_as_designed(trace) else '✗'}"
    return (
        f'<tr><td><a href="{escape(link)}">{escape(name)}</a></td>'
        f'<td><span class="badge {tone}">{escape(label)}</span></td>'
        f"<td>{escape(expected)}</td>"
        f"<td>{len(trace.steps)}</td><td>{escape(trace.goal)}</td></tr>"
    )


def _failed_as_designed(trace: RunTrace) -> bool:
    return trace.eval is not None and trace.eval.outcome is trace.eval.expected


def _script_json(data: dict[str, Any]) -> str:
    """JSON that is safe inside a <script> element: no "<" can start "</script>"."""
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def _template(name: str) -> str:
    style = _TEMPLATES.joinpath("style.css").read_text()
    return _fill(_TEMPLATES.joinpath(name).read_text(), _STYLE_MARKER, style)


def _fill(template: str, marker: str, content: str) -> str:
    if template.count(marker) != 1:
        raise ValueError(f"Template must contain {marker!r} exactly once")
    return template.replace(marker, content)
