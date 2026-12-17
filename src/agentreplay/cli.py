"""The ``agentreplay`` command-line tool."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from .diff import BOTH_CHANGED, DIFFERENT_CALL, ONLY_A, ONLY_B, SAME, diff_runs, pretty, text_diff
from .errors import AgentReplayError
from .models import Run, Step
from .runner import branch_env, replay_env, run_child
from .store import Store, default_db_path, load_fixture
from .testgen import make_test

app = typer.Typer(
    name="agentreplay",
    help="Record, replay and branch AI agent runs locally, then turn failures into tests.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

_PASSTHROUGH = {"allow_extra_args": True, "ignore_unknown_options": True}


@app.callback()
def _root(
    db: Path | None = typer.Option(
        None,
        "--db",
        envvar="AGENTREPLAY_DB",
        help="Trace database (default .agentreplay/traces.db).",
    ),
) -> None:
    if db is not None:
        os.environ["AGENTREPLAY_DB"] = str(db.expanduser().resolve())


def _store() -> Store:
    path = default_db_path()
    if not path.exists():
        raise AgentReplayError(
            f"No trace database at {path}. Record a run first, or pass --db / set AGENTREPLAY_DB."
        )
    return Store(path)


# ---------------------------------------------------------------- formatting


def _ago(ts: float) -> str:
    seconds = max(0, int(dt.datetime.now().timestamp() - ts))
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{seconds // size}{unit} ago"
    return f"{seconds}s ago"


def _ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value / 1000:.2f}s" if value >= 1000 else f"{value:.0f}ms"


def _cost(value: float | None) -> str:
    return "-" if value is None else f"${value:.4f}"


def _status(status: str) -> Text:
    style = {"ok": "green", "error": "red", "running": "yellow"}.get(status, "white")
    return Text(status, style=style)


def _short_err(err: dict[str, Any] | None) -> str:
    if not err:
        return ""
    return f"{str(err.get('type', '')).split(':')[-1]}: {err.get('message', '')}"


def _preview(step: Step, width: int = 70) -> str:
    text = _short_err(step.error) if step.error else _output_text(step.output)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _output_text(output: Any) -> str:
    """Pull readable text out of common LLM response shapes, else compact JSON."""
    data = output
    if isinstance(data, dict) and data.get("__ar_type__") in ("pydantic", "dataclass"):
        data = data.get("data") or data.get("fields")
    if isinstance(data, dict):
        content = data.get("content")
        if isinstance(content, list):  # Anthropic
            texts = []
            for block in content:
                if isinstance(block, dict):
                    inner = block.get("fields", block) if "__ar_type__" in block else block
                    if inner.get("type") == "text" and inner.get("text"):
                        texts.append(str(inner["text"]))
            if texts:
                return " ".join(texts)
        choices = data.get("choices")
        if isinstance(choices, list) and choices:  # OpenAI
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg["content"])
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False, default=str)


def _print_run_header(run: Run) -> None:
    console.print(f"[bold]{run.name}[/bold]  [dim]{run.id}[/dim]  ", _status(run.status))
    bits = [f"recorded {_ago(run.created_at)}", f"took {_ms(run.duration_ms)}"]
    if run.parent_run_id:
        bits.append(f"branch of {run.parent_run_id} at step {run.branch_from_step}")
    if run.metadata.get("model_override"):
        bits.append(f"model → {run.metadata['model_override']}")
    console.print("[dim]" + " · ".join(bits) + "[/dim]")
    if run.error:
        console.print(f"[red]{_short_err(run.error)}[/red]")


def _resolve(store: Store, ref: str) -> str:
    return store.resolve(ref)


# ---------------------------------------------------------------- commands


@app.command("list")
def list_runs(
    limit: int = typer.Option(20, "--limit", "-n", help="How many runs to show."),
) -> None:
    """List recorded runs, newest first."""
    with _store() as store:
        runs = store.list_runs(limit)
    if not runs:
        console.print("No runs recorded yet.")
        return
    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("id", "name", "status", "steps", "tokens", "cost", "time", "when", "note"):
        table.add_column(
            col, justify="right" if col in ("steps", "tokens", "cost", "time") else "left"
        )
    for r in runs:
        tokens = (r["input_tokens"] or 0) + (r["output_tokens"] or 0)
        note = ""
        if r["parent_run_id"]:
            note = f"branch of {r['parent_run_id'][:8]} @{r['branch_from_step']}"
        elif r["error"]:
            note = _short_err(r["error"])[:40]
        table.add_row(
            r["id"],
            r["name"],
            _status(r["status"]),
            str(r["step_count"]),
            str(tokens) if tokens else "-",
            _cost(r["cost_usd"]),
            _ms(r["duration_ms"]),
            _ago(r["created_at"]),
            note,
        )
    console.print(table)


@app.command()
def show(
    run: str = typer.Argument("last", help="Run id, unique prefix, or 'last'."),
    step: int | None = typer.Option(None, "--step", "-s", help="Show one step in full."),
) -> None:
    """Show a run's steps, or the full inputs and output of one step."""
    with _store() as store:
        run_id = _resolve(store, run)
        r = store.get_run(run_id)
        steps = store.get_steps(run_id)
    _print_run_header(r)
    console.print()

    if step is not None:
        match = next((s for s in steps if s.seq == step), None)
        if match is None:
            raise AgentReplayError(f"Run {run_id} has no step {step}")
        console.print(f"[bold]Step {match.seq}[/bold]  {match.kind}  [cyan]{match.name}[/cyan]")
        meta = [f"latency {_ms(match.latency_ms)}"]
        if match.model:
            meta.append(f"model {match.model}")
        if match.input_tokens is not None:
            meta.append(f"tokens {match.input_tokens} in / {match.output_tokens} out")
        if match.meta.get("overridden"):
            meta.append("output overridden in branch")
        console.print("[dim]" + " · ".join(meta) + "[/dim]\n")
        console.print("[bold]Inputs[/bold]")
        console.print(Syntax(pretty(match.inputs), "json", word_wrap=True))
        if match.error:
            console.print("[bold red]Error[/bold red]")
            console.print(match.error.get("traceback") or _short_err(match.error))
        else:
            console.print("[bold]Output[/bold]")
            console.print(Syntax(pretty(match.output), "json", word_wrap=True))
        return

    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("#", "kind", "name", "time", "tokens", "result"):
        table.add_column(col, justify="right" if col in ("#", "time", "tokens") else "left")
    depth: dict[int, int] = {}
    for s in steps:
        depth[s.seq] = depth.get(s.parent_seq, -1) + 1 if s.parent_seq is not None else 0
        indent = "  " * depth[s.seq] + ("└ " if depth[s.seq] else "")
        tokens = "-"
        if s.input_tokens is not None or s.output_tokens is not None:
            tokens = f"{s.input_tokens or 0}/{s.output_tokens or 0}"
        result = Text(_preview(s), style="red" if s.error else "")
        if s.meta.get("overridden"):
            result = Text("[override] ", style="magenta") + result
        table.add_row(str(s.seq), s.kind, indent + s.name, _ms(s.latency_ms), tokens, result)
    console.print(table)
    console.print(f"\n[dim]agentreplay show {r.id} --step N  for full inputs and output[/dim]")


def _print_report_line(report: Any) -> None:
    if report.mismatch:
        console.print(f"[bold red]Mismatch:[/bold red] {report.mismatch.get('message')}")


@app.command(context_settings=_PASSTHROUGH)
def replay(
    ctx: typer.Context,
    run: str = typer.Argument("last", help="Run id, prefix, 'last', or a .json run file."),
    loose: bool = typer.Option(
        False, "--loose", help="Match calls by name only, not by exact inputs."
    ),
) -> None:
    """Re-run a recorded program using the recorded LLM and tool results.

    The program's command is taken from the recording. To run something else, put it
    after --, e.g.  agentreplay replay last -- python my_agent.py "question"
    """
    if run.endswith(".json") and Path(run).exists():
        source_run, _ = load_fixture(run)
        source = str(Path(run).resolve())
    else:
        with _store() as store:
            source = _resolve(store, run)
            source_run = store.get_run(source)
    command = list(ctx.args) or source_run.command
    if not command:
        raise AgentReplayError("The run has no recorded command; pass one after --")
    console.print(
        f"[dim]Replaying {source_run.id} ({source_run.name}): {' '.join(command)}[/dim]\n"
    )
    db = os.environ.get("AGENTREPLAY_DB") or str(default_db_path())
    code, report, _ = run_child(
        command, env=replay_env(source, strict=not loose, db=db), cwd=source_run.cwd
    )
    if report is None:
        raise AgentReplayError(
            f"The program exited with code {code} without reaching agentreplay.record()."
        )
    console.print()
    if report.mismatch:
        _print_report_line(report)
        raise typer.Exit(1)
    if report.reproduced:
        console.print(
            f"[bold green]Reproduced[/bold green] run {report.source_run_id}: "
            f"{report.steps_replayed} steps replayed, 0 API calls made."
        )
    else:
        console.print(
            f"[bold yellow]Different outcome[/bold yellow]: recording ended "
            f"'{report.source_status}', replay ended '{report.status}'."
        )
    raise typer.Exit(0 if report.mismatch is None else 1)


def _parse_overrides(values: list[str]) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for item in values:
        step_text, sep, raw = item.partition("=")
        if not sep or not step_text.strip().isdigit():
            raise typer.BadParameter(f"--set expects STEP=JSON, got {item!r}")
        if raw.startswith("@"):
            raw = Path(raw[1:]).read_text(encoding="utf-8")
        try:
            out[int(step_text)] = json.loads(raw)
        except json.JSONDecodeError:
            out[int(step_text)] = raw  # treat as a plain string
    return out


@app.command(context_settings=_PASSTHROUGH)
def branch(
    ctx: typer.Context,
    run: str = typer.Argument(..., help="Run id, prefix or 'last'."),
    from_step: int = typer.Option(..., "--from-step", "-f", help="First step to run live."),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Use this model for live LLM calls."
    ),
    set_: list[str] = typer.Option(
        [], "--set", help="Make step N return this JSON instead of running: N=JSON or N=@file."
    ),
    name: str | None = typer.Option(None, "--name", help="Name for the new run."),
    loose: bool = typer.Option(False, "--loose", help="Match replayed calls by name only."),
) -> None:
    """Replay a run up to a step, then continue live and save the result as a new run.

    Edit your prompt and branch, try another model with --model, or force a tool result
    with --set. Steps before --from-step come from the recording, so they cost nothing.
    """
    with _store() as store:
        source = _resolve(store, run)
        source_run = store.get_run(source)
    command = list(ctx.args) or source_run.command
    if not command:
        raise AgentReplayError("The run has no recorded command; pass one after --")
    overrides = _parse_overrides(set_)
    console.print(
        f"[dim]Branching {source_run.id} from step {from_step}: {' '.join(command)}[/dim]\n"
    )
    db = os.environ.get("AGENTREPLAY_DB") or str(default_db_path())
    code, report, _ = run_child(
        command,
        env=branch_env(
            source,
            from_step=from_step,
            overrides=overrides,
            model=model,
            name=name,
            strict=not loose,
            db=db,
        ),
        cwd=source_run.cwd,
    )
    if report is None or report.new_run_id is None:
        raise AgentReplayError(
            f"The program exited with code {code} without reaching agentreplay.record()."
        )
    console.print()
    if report.mismatch:
        _print_report_line(report)
    console.print(
        f"[bold]New run {report.new_run_id}[/bold] ({_status(report.status).plain}). "
        f"Compare: [cyan]agentreplay diff {source_run.id} {report.new_run_id}[/cyan]"
    )
    with _store() as store:
        _print_diff(store, source_run.id, report.new_run_id, detail=False)


_STATUS_STYLE = {
    SAME: ("same", "dim"),
    "input_changed": ("inputs differ", "yellow"),
    "output_changed": ("output differs", "yellow"),
    BOTH_CHANGED: ("inputs + output differ", "red"),
    DIFFERENT_CALL: ("different call", "red"),
    ONLY_A: ("only in A", "magenta"),
    ONLY_B: ("only in B", "cyan"),
}


def _print_diff(store: Store, a_id: str, b_id: str, *, detail: bool) -> None:
    a_run, b_run = store.get_run(a_id), store.get_run(b_id)
    result = diff_runs(store.get_steps(a_id), store.get_steps(b_id))
    console.print(
        f"\nA = {a_run.id} ({a_run.name}, {a_run.status})   "
        f"B = {b_run.id} ({b_run.name}, {b_run.status})"
    )
    table = Table(box=None, header_style="bold", pad_edge=False)
    for col in ("#", "A", "B", "status"):
        table.add_column(col, justify="right" if col == "#" else "left")
    for row in result.rows:
        label, style = _STATUS_STYLE.get(row.status, (row.status, ""))
        marker = " ◀ first divergence" if row.seq == result.first_divergence else ""
        table.add_row(
            str(row.seq),
            f"{row.a.kind} {row.a.name}" if row.a else "-",
            f"{row.b.kind} {row.b.name}" if row.b else "-",
            Text(label + marker, style=style),
        )
    console.print(table)
    if result.identical:
        console.print("\n[green]The runs are identical.[/green]")
        return
    if not detail:
        return
    row = next(r for r in result.rows if r.seq == result.first_divergence)
    console.print(f"\n[bold]Step {row.seq}[/bold] ({_STATUS_STYLE[row.status][0]})")
    if row.a and row.b:
        if row.a.fingerprint != row.b.fingerprint:
            console.print("[bold]Inputs[/bold]")
            console.print(Syntax(text_diff(row.a.inputs, row.b.inputs, "A", "B"), "diff"))
        a_res = row.a.error or row.a.output
        b_res = row.b.error or row.b.output
        if a_res != b_res:
            console.print("[bold]Output[/bold]")
            console.print(Syntax(text_diff(a_res, b_res, "A", "B"), "diff"))


@app.command()
def diff(
    a: str = typer.Argument(..., help="First run (id, prefix or 'last')."),
    b: str = typer.Argument(..., help="Second run."),
) -> None:
    """Compare two runs step by step and show where they first differ."""
    with _store() as store:
        _print_diff(store, _resolve(store, a), _resolve(store, b), detail=True)


@app.command("make-test")
def make_test_cmd(
    run: str = typer.Argument("last", help="Run id, prefix or 'last'."),
    out: Path = typer.Option(Path("tests"), "--out", "-o", help="Directory for the test file."),
) -> None:
    """Turn a recorded run into a pytest regression test that runs offline."""
    with _store() as store:
        run_id = _resolve(store, run)
        path = make_test(store, run_id, out)
    try:
        shown = path.relative_to(Path.cwd())
    except ValueError:
        shown = path
    console.print(
        f"Wrote [bold]{shown}[/bold] (fixture in {shown.parent / 'agentreplay_fixtures'})"
    )
    console.print(f"Run it with: [cyan]pytest {shown}[/cyan]")


@app.command()
def export(
    run: str = typer.Argument("last", help="Run id, prefix or 'last'."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="File to write (default stdout)."
    ),
) -> None:
    """Export a run as a self-contained JSON file (replay it with `agentreplay replay FILE`)."""
    with _store() as store:
        data = store.export_run(_resolve(store, run))
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if output:
        output.write_text(text, encoding="utf-8")
        console.print(f"Wrote {output}")
    else:
        sys.stdout.write(text + "\n")


@app.command()
def delete(
    run: str = typer.Argument(..., help="Run id or prefix."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
) -> None:
    """Delete a run and its steps."""
    with _store() as store:
        run_id = _resolve(store, run)
        if not yes and not typer.confirm(f"Delete run {run_id}?"):
            raise typer.Exit(1)
        store.delete_run(run_id)
    console.print(f"Deleted {run_id}")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Address to listen on."),
    port: int = typer.Option(8765, help="Port to listen on."),
) -> None:
    """Open the local web UI: run list, step timeline and side-by-side diff."""
    try:
        import uvicorn

        from .ui.server import create_app
    except ImportError:
        raise AgentReplayError(
            'The UI needs extra packages: pip install "agentreplay[ui]"'
        ) from None
    db = default_db_path()
    console.print(f"Agent Replay UI on [cyan]http://{host}:{port}[/cyan]  (database: {db})")
    uvicorn.run(create_app(db), host=host, port=port, log_level="warning")


def main() -> None:
    try:
        app()
    except AgentReplayError as exc:
        err_console.print(f"[red]error:[/red] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
