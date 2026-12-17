"""Re-run a recorded program in replay or branch mode, in a child process.

The child is the user's own program, started with ``AGENTREPLAY_*`` variables set. Its
``record()`` block picks them up, and when it finishes it writes a JSON report to the file
named by ``AGENTREPLAY_REPORT``, which we read back here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .session import ReplayReport


def build_command(command: Sequence[str]) -> list[str]:
    """Turn a recorded command into something we can run with the current interpreter."""
    cmd = list(command)
    if not cmd:
        return cmd
    first = cmd[0]
    if first.endswith(".py") or first in ("-m", "-c", "-u", "-X", "-O", "-W"):
        return [sys.executable, *cmd]
    if Path(first).name.lower() in ("python", "python3", "python.exe", "python3.exe"):
        return [sys.executable, *cmd[1:]]
    return cmd


def run_child(
    command: Sequence[str],
    *,
    env: dict[str, str],
    cwd: str | os.PathLike[str] | None = None,
    capture: bool = False,
) -> tuple[int, ReplayReport | None, str]:
    """Run ``command`` with extra environment variables; return (exit code, report, output)."""
    fd, report_path = tempfile.mkstemp(prefix="agentreplay-", suffix=".json")
    os.close(fd)
    os.unlink(report_path)  # the child creates it; absence means it never got that far
    child_env = {**os.environ, **env, "AGENTREPLAY_REPORT": report_path}
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.run(
            build_command(command),
            cwd=str(cwd) if cwd else None,
            env=child_env,
            capture_output=capture,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        output = (proc.stdout or "") + (proc.stderr or "") if capture else ""
        report: ReplayReport | None = None
        if os.path.exists(report_path):
            data: dict[str, Any] = json.loads(Path(report_path).read_text(encoding="utf-8"))
            report = ReplayReport.from_dict(data)
            report.output = output
        return proc.returncode, report, output
    finally:
        if os.path.exists(report_path):
            os.unlink(report_path)


def replay_env(
    source: str, *, strict: bool, db: str | None = None, stop_at_end: bool = False
) -> dict[str, str]:
    env = {
        "AGENTREPLAY_MODE": "replay",
        "AGENTREPLAY_STRICT": "1" if strict else "0",
        "AGENTREPLAY_STOP_AT_END": "1" if stop_at_end else "0",
    }
    if source.endswith(".json"):
        env["AGENTREPLAY_SOURCE"] = str(Path(source).resolve())
    else:
        env["AGENTREPLAY_RUN"] = source
    if db:
        env["AGENTREPLAY_DB"] = db
    return env


def branch_env(
    run_id: str,
    *,
    from_step: int,
    overrides: dict[int, Any] | None = None,
    model: str | None = None,
    name: str | None = None,
    strict: bool = True,
    db: str | None = None,
) -> dict[str, str]:
    env = {
        "AGENTREPLAY_MODE": "branch",
        "AGENTREPLAY_RUN": run_id,
        "AGENTREPLAY_FROM_STEP": str(from_step),
        "AGENTREPLAY_STRICT": "1" if strict else "0",
        "AGENTREPLAY_OVERRIDES": json.dumps({str(k): v for k, v in (overrides or {}).items()}),
    }
    if model:
        env["AGENTREPLAY_MODEL"] = model
    if name:
        env["AGENTREPLAY_BRANCH_NAME"] = name
    if db:
        env["AGENTREPLAY_DB"] = db
    return env
