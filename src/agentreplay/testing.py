"""Helpers for regression tests built from recorded runs."""

from __future__ import annotations

import os
from pathlib import Path

from .runner import replay_env, run_child
from .session import ReplayReport
from .store import load_fixture


def replay_command(
    fixture: str | os.PathLike[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    strict: bool = False,
    command: list[str] | None = None,
    stop_at_end: bool = True,
) -> ReplayReport:
    """Re-run the program recorded in ``fixture`` against the recorded LLM and tool results.

    Runs offline: no API keys and no network calls for traced steps. Returns the replay
    report; the generated tests assert ``report.ok``.

    ``stop_at_end`` (on by default) matters for runs that crashed: the recording stops at
    the crash, and once the bug is fixed the program goes further and asks for steps that
    were never recorded. Instead of failing, the replay stops there and counts as passed,
    because the code now handles every recorded response without crashing.
    """
    fixture = Path(fixture).resolve()
    run, _ = load_fixture(fixture)
    cmd = command or run.command
    if not cmd:
        raise AssertionError(
            f"Run {run.id} has no recorded command. Pass command=[...] to replay_command()."
        )
    code, report, output = run_child(
        cmd,
        env=replay_env(str(fixture), strict=strict, stop_at_end=stop_at_end),
        cwd=cwd or run.cwd,
        capture=True,
    )
    if report is None:
        raise AssertionError(
            f"The program exited (code {code}) without reaching agentreplay.record(), so "
            f"nothing was replayed. Output:\n{output}"
        )
    return report
