"""SQLite storage for runs and steps.

One local file (``.agentreplay/traces.db`` by default) holds everything: no server and no
account. Inputs and outputs are stored as JSON text so the database is easy to inspect with
any SQLite tool.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .errors import RunNotFoundError
from .models import Run, Step

SCHEMA_VERSION = 1
FIXTURE_FORMAT = "agentreplay-run"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    status           TEXT NOT NULL,
    mode             TEXT NOT NULL,
    created_at       REAL NOT NULL,
    finished_at      REAL,
    parent_run_id    TEXT,
    branch_from_step INTEGER,
    seed             INTEGER,
    command          TEXT NOT NULL DEFAULT '[]',
    cwd              TEXT,
    metadata         TEXT NOT NULL DEFAULT '{}',
    error            TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs (created_at DESC);

CREATE TABLE IF NOT EXISTS steps (
    run_id        TEXT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    seq           INTEGER NOT NULL,
    parent_seq    INTEGER,
    kind          TEXT NOT NULL,
    name          TEXT NOT NULL,
    fingerprint   TEXT NOT NULL,
    inputs        TEXT NOT NULL,
    output        TEXT,
    error         TEXT,
    started_at    REAL NOT NULL,
    latency_ms    REAL NOT NULL,
    model         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    meta          TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (run_id, seq)
);
"""


def default_db_path() -> Path:
    env = os.environ.get("AGENTREPLAY_DB")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / ".agentreplay" / "traces.db").resolve()


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _loads(text: str | None) -> Any:
    return None if text is None else json.loads(text)


class Store:
    """Thread-safe access to one trace database."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path).expanduser().resolve() if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # Autocommit mode: every step is written as soon as it finishes, so a crash
        # still leaves a usable trace (that is usually the run you want to debug).
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ runs

    def insert_run(self, run: Run) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (id, name, status, mode, created_at, finished_at, parent_run_id,"
                " branch_from_step, seed, command, cwd, metadata, error)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.id,
                    run.name,
                    run.status,
                    run.mode,
                    run.created_at,
                    run.finished_at,
                    run.parent_run_id,
                    run.branch_from_step,
                    run.seed,
                    _dumps(run.command),
                    run.cwd,
                    _dumps(run.metadata),
                    _dumps(run.error) if run.error else None,
                ),
            )

    def finish_run(
        self, run_id: str, *, status: str, finished_at: float, error: dict[str, Any] | None
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, finished_at = ?, error = ? WHERE id = ?",
                (status, finished_at, _dumps(error) if error else None, run_id),
            )

    def get_run(self, run_id: str) -> Run:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(f"No run with id {run_id!r} in {self.path}")
        return self._row_to_run(row)

    def resolve(self, ref: str) -> str:
        """Turn ``ref`` into a full run id. Accepts a full id, a unique prefix, or ``last``."""
        with self._lock:
            if ref in ("last", "latest"):
                row = self._conn.execute(
                    "SELECT id FROM runs ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if row is None:
                    raise RunNotFoundError(f"No runs recorded yet in {self.path}")
                return str(row["id"])
            rows = self._conn.execute(
                "SELECT id FROM runs WHERE substr(id, 1, ?) = ? LIMIT 3",
                (len(ref), ref),
            ).fetchall()
        ids = sorted({r["id"] for r in rows})
        if ref in ids:
            return ref
        if not ids:
            raise RunNotFoundError(f"No run matches {ref!r} in {self.path}")
        if len(ids) > 1:
            raise RunNotFoundError(f"{ref!r} matches more than one run: {', '.join(ids)}")
        return str(ids[0])

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Runs, newest first, with step counts, token totals and cost."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.*,
                       COUNT(s.seq)          AS step_count,
                       SUM(s.input_tokens)   AS input_tokens,
                       SUM(s.output_tokens)  AS output_tokens,
                       SUM(s.cost_usd)       AS cost_usd
                FROM runs r LEFT JOIN steps s ON s.run_id = r.id
                GROUP BY r.id
                ORDER BY r.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            run = self._row_to_run(row)
            out.append(
                {
                    **run.to_dict(),
                    "duration_ms": run.duration_ms,
                    "step_count": row["step_count"],
                    "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"],
                    "cost_usd": row["cost_usd"],
                }
            )
        return out

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM steps WHERE run_id = ?", (run_id,))
            self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # ----------------------------------------------------------------- steps

    def insert_step(self, step: Step) -> None:
        self.insert_steps([step])

    def insert_steps(self, steps: Iterable[Step]) -> None:
        rows = [
            (
                s.run_id,
                s.seq,
                s.parent_seq,
                s.kind,
                s.name,
                s.fingerprint,
                _dumps(s.inputs),
                _dumps(s.output) if s.error is None else None,
                _dumps(s.error) if s.error else None,
                s.started_at,
                s.latency_ms,
                s.model,
                s.input_tokens,
                s.output_tokens,
                s.cost_usd,
                _dumps(s.meta),
            )
            for s in steps
        ]
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT INTO steps (run_id, seq, parent_seq, kind, name, fingerprint, inputs,"
                " output, error, started_at, latency_ms, model, input_tokens, output_tokens,"
                " cost_usd, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def get_steps(self, run_id: str) -> list[Step]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
        return [self._row_to_step(r) for r in rows]

    # -------------------------------------------------------------- fixtures

    def export_run(self, run_id: str) -> dict[str, Any]:
        """A self-contained JSON document for the run: used for CI fixtures and sharing."""
        run = self.get_run(run_id)
        return {
            "format": FIXTURE_FORMAT,
            "version": SCHEMA_VERSION,
            "run": run.to_dict(),
            "steps": [s.to_dict() for s in self.get_steps(run_id)],
        }

    # ---------------------------------------------------------------- rows

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> Run:
        return Run(
            id=row["id"],
            name=row["name"],
            status=row["status"],
            mode=row["mode"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            parent_run_id=row["parent_run_id"],
            branch_from_step=row["branch_from_step"],
            seed=row["seed"],
            command=_loads(row["command"]) or [],
            cwd=row["cwd"],
            metadata=_loads(row["metadata"]) or {},
            error=_loads(row["error"]),
        )

    @staticmethod
    def _row_to_step(row: sqlite3.Row) -> Step:
        return Step(
            run_id=row["run_id"],
            seq=row["seq"],
            parent_seq=row["parent_seq"],
            kind=row["kind"],
            name=row["name"],
            fingerprint=row["fingerprint"],
            inputs=_loads(row["inputs"]),
            output=_loads(row["output"]),
            error=_loads(row["error"]),
            started_at=row["started_at"],
            latency_ms=row["latency_ms"],
            model=row["model"],
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            cost_usd=row["cost_usd"],
            meta=_loads(row["meta"]) or {},
        )


def load_fixture(path: str | os.PathLike[str]) -> tuple[Run, list[Step]]:
    """Read a run exported with :meth:`Store.export_run`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FIXTURE_FORMAT:
        raise ValueError(f"{path} is not an Agent Replay run file")
    return Run.from_dict(data["run"]), [Step.from_dict(s) for s in data["steps"]]


def load_source(ref: str, store: Store | None = None) -> tuple[Run, list[Step]]:
    """Load a run either from a ``.json`` fixture path or from the database."""
    if ref.endswith(".json") and Path(ref).exists():
        return load_fixture(ref)
    own = store is None
    st = store or Store()
    try:
        run_id = st.resolve(ref)
        return st.get_run(run_id), st.get_steps(run_id)
    finally:
        if own:
            st.close()
