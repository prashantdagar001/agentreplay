"""End-to-end tests: real child processes, the CLI, generated tests and the UI API."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentreplay.cli import app

BUGGY = textwrap.dedent(
    """
    import os
    import agentreplay as ar

    @ar.trace_tool
    def fetch_price(item):
        # When recording with DEMO_CHATTY=1 the "API" adds a currency suffix.
        return "42 USD" if os.environ.get("DEMO_CHATTY") else "42"

    def parse(text):
        return int(text)

    with ar.record("pricing"):
        print("price:", parse(fetch_price("apple")))
    """
)

FIXED = BUGGY.replace("return int(text)", "return int(text.split()[0])")


def run_script(
    project: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "agent.py"],
        cwd=project,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "agent.py").write_text(BUGGY, encoding="utf-8")
    return proj


def test_record_then_replay_from_cli(project: Path, store: Any) -> None:
    result = run_script(project, {"DEMO_CHATTY": "1"})
    assert result.returncode != 0 and "ValueError" in result.stderr
    run = store.list_runs()[0]
    assert run["status"] == "error" and run["command"] == ["agent.py"]

    runner = CliRunner()
    listed = runner.invoke(app, ["list"])
    assert listed.exit_code == 0 and run["id"] in listed.output

    shown = runner.invoke(app, ["show", "last"])
    assert shown.exit_code == 0 and "fetch_price" in shown.output and "42 USD" in shown.output

    step = runner.invoke(app, ["show", run["id"][:6], "--step", "1"])
    assert step.exit_code == 0 and "apple" in step.output

    # Replay WITHOUT DEMO_CHATTY: the recorded "42 USD" is served, so the crash reproduces.
    replayed = runner.invoke(app, ["replay", "last"])
    assert replayed.exit_code == 0, replayed.output
    assert "Reproduced" in replayed.output


def test_branch_from_cli_with_override(project: Path, store: Any) -> None:
    run_script(project, {"DEMO_CHATTY": "1"})
    source = store.list_runs()[0]["id"]
    runner = CliRunner()
    result = runner.invoke(app, ["branch", source, "--from-step", "1", "--set", '1="7"'])
    assert result.exit_code == 0, result.output
    assert "New run" in result.output

    runs = store.list_runs()
    branch = next(r for r in runs if r["parent_run_id"] == source)
    assert branch["status"] == "ok"
    assert store.get_steps(branch["id"])[0].output == "7"

    diffed = runner.invoke(app, ["diff", source, branch["id"]])
    assert diffed.exit_code == 0 and "first divergence" in diffed.output


def test_generated_test_fails_then_passes_after_fix(project: Path, store: Any) -> None:
    run_script(project, {"DEMO_CHATTY": "1"})
    runner = CliRunner()
    out_dir = project / "tests"
    made = runner.invoke(app, ["make-test", "last", "--out", str(out_dir)])
    assert made.exit_code == 0, made.output
    test_files = list(out_dir.glob("test_agentreplay_pricing_*.py"))
    assert len(test_files) == 1
    assert len(list((out_dir / "agentreplay_fixtures").glob("*.json"))) == 1

    def run_generated() -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTREPLAY_")}
        env.pop("DEMO_CHATTY", None)
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test_files[0])],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    before = run_generated()
    assert before.returncode == 1, before.stdout + before.stderr
    assert "ValueError" in before.stdout

    (project / "agent.py").write_text(FIXED, encoding="utf-8")
    after = run_generated()
    assert after.returncode == 0, after.stdout + after.stderr


def test_replay_from_exported_file(project: Path, store: Any, tmp_path: Path) -> None:
    run_script(project, {"DEMO_CHATTY": "1"})
    exported = tmp_path / "run.json"
    runner = CliRunner()
    assert runner.invoke(app, ["export", "last", "-o", str(exported)]).exit_code == 0

    from agentreplay.testing import replay_command

    report = replay_command(exported, cwd=project)
    assert report.status == "error" and report.reproduced


def test_unknown_run_is_a_clean_error(store: Any) -> None:
    store.list_runs()  # creates the database
    result = CliRunner().invoke(app, ["show", "nope"])
    assert result.exit_code != 0
    assert "No run matches" in str(result.exception)


def test_ui_api(project: Path, store: Any) -> None:
    fastapi = pytest.importorskip("fastapi")
    del fastapi
    from fastapi.testclient import TestClient

    from agentreplay.ui.server import create_app

    run_script(project, {"DEMO_CHATTY": "1"})
    run_script(project)
    client = TestClient(create_app(store.path))

    assert "Agent Replay" in client.get("/").text
    runs = client.get("/api/runs").json()
    assert len(runs) == 2
    detail = client.get(f"/api/runs/{runs[0]['id']}").json()
    assert detail["steps"][0]["name"] == "fetch_price"
    diff = client.get(f"/api/diff?a={runs[0]['id']}&b={runs[1]['id']}").json()
    assert diff["first_divergence"] == 1
    assert client.get("/api/runs/doesnotexist").status_code == 404
