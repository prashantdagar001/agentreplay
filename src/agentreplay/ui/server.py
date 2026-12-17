"""A small read-only JSON API plus a single static page.

It binds to 127.0.0.1 by default and never writes to the database.
"""

from __future__ import annotations

import os
from importlib import resources
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from ..diff import diff_runs
from ..errors import RunNotFoundError
from ..store import Store


def create_app(db_path: str | os.PathLike[str]) -> FastAPI:
    app = FastAPI(title="Agent Replay", docs_url=None, redoc_url=None)

    def open_store() -> Store:
        return Store(db_path)

    def resolve(store: Store, ref: str) -> str:
        try:
            return store.resolve(ref)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files("agentreplay.ui").joinpath("static/index.html").read_text("utf-8")

    @app.get("/api/runs")
    def runs(limit: int = 200) -> list[dict[str, Any]]:
        with open_store() as store:
            return store.list_runs(limit)

    @app.get("/api/runs/{ref}")
    def run(ref: str) -> dict[str, Any]:
        with open_store() as store:
            run_id = resolve(store, ref)
            r = store.get_run(run_id)
            return {
                "run": {**r.to_dict(), "duration_ms": r.duration_ms},
                "steps": [s.to_dict() for s in store.get_steps(run_id)],
            }

    @app.get("/api/diff")
    def diff(a: str, b: str) -> dict[str, Any]:
        with open_store() as store:
            a_id, b_id = resolve(store, a), resolve(store, b)
            result = diff_runs(store.get_steps(a_id), store.get_steps(b_id))
            return {
                "a": store.get_run(a_id).to_dict(),
                "b": store.get_run(b_id).to_dict(),
                **result.to_dict(),
            }

    return app
