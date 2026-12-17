"""The engine: one ``Session`` per run, in one of three modes.

* ``record`` - every traced call runs for real and is saved as a step.
* ``replay`` - no traced call runs. Each call is matched to the next recorded step and gets
  the recorded result (or the recorded exception). The program re-executes exactly as before,
  without network access, API keys or cost.
* ``branch`` - replay up to a chosen step, then switch to live calls and save the result as a
  new run linked to the original. Use it to try a new prompt, model or tool result from the
  point where a run went wrong, without paying for (or re-rolling) the steps before it.

Every traced call goes through :meth:`Session.run_step`. The flow is:

    prepare  -> decide: serve from recording, use an override, or call live
    execute  -> call the real function (live only), timing it
    complete -> serialize, redact and save the step (record / branch only)

Steps are numbered in the order calls *start*. A call made inside another traced call (an
LLM call inside a tool, say) records its parent's number. When a parent is served from the
recording its body never runs, so replay skips the parent's children too.
"""

from __future__ import annotations

import contextvars
import dataclasses
import json
import os
import random
import sys
import threading
import time
import uuid as _uuid
import warnings
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .diff import text_diff
from .errors import AgentReplayError, RecordingExhausted, ReplayMismatchError
from .models import Run, Step
from .pricing import cost_for
from .redact import Redactor, default_redactor
from .serialize import (
    AttrDict,
    error_from_dict,
    error_to_dict,
    fingerprint,
    from_jsonable,
    to_jsonable,
)
from .store import Store, load_source

UsageFn = Callable[[Any], "tuple[int | None, int | None]"]


class Mode(str, Enum):
    RECORD = "record"
    REPLAY = "replay"
    BRANCH = "branch"


_MISSING: Any = object()

# The active session. A ContextVar follows asyncio tasks; the module-level fallback makes
# calls from worker threads (which start with an empty context) part of the same run.
_current: contextvars.ContextVar[Session | None] = contextvars.ContextVar(
    "agentreplay_session", default=None
)
_parent_seq: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "agentreplay_parent_seq", default=None
)
_global_lock = threading.Lock()
_global_session: Session | None = None


def current_session() -> Session | None:
    session = _current.get()
    return session if session is not None else _global_session


def new_run_id() -> str:
    return _uuid.uuid4().hex[:12]


def _current_command() -> list[str]:
    argv = list(getattr(sys, "orig_argv", sys.argv))
    return argv[1:] if len(argv) > 1 else []


@dataclass
class _Prepared:
    seq: int
    parent_seq: int | None
    kind: str
    name: str
    inputs: Any
    inputs_json: Any
    fingerprint: str
    recorded: Step | None = None
    override: Any = _MISSING
    started_at: float = 0.0
    t0: float = 0.0


# ----------------------------------------------------------------------------- reports


@dataclass
class ReplayReport:
    """What happened when a run was replayed or branched."""

    mode: str
    source_run_id: str
    source_name: str
    source_status: str
    source_error: dict[str, Any] | None
    status: str
    error: dict[str, Any] | None
    steps_replayed: int
    steps_live: int
    unconsumed_steps: int
    mismatch: dict[str, Any] | None
    new_run_id: str | None = None
    switch_seq: int | None = None
    stopped_at_end: bool = False
    output: str = ""

    @property
    def ok(self) -> bool:
        """The run finished without an exception and matched the recording."""
        return self.status == "ok" and self.mismatch is None

    @property
    def reproduced(self) -> bool:
        """The replay ended the same way as the recording (same success or same error)."""
        if self.mismatch is not None or self.status != self.source_status:
            return False
        if self.error is None or self.source_error is None:
            return self.error is None and self.source_error is None
        return (self.error.get("type"), self.error.get("message")) == (
            self.source_error.get("type"),
            self.source_error.get("message"),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayReport:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def describe(self) -> str:
        def fmt_err(err: dict[str, Any] | None) -> str:
            if not err:
                return "ok"
            short_type = str(err.get("type", "")).split(":")[-1]
            return f"error {short_type}: {err.get('message', '')}"

        lines = [
            f"{self.mode.title()} of run {self.source_run_id} ({self.source_name})",
            f"  steps served from recording: {self.steps_replayed}, live: {self.steps_live}",
            f"  result:    {fmt_err(self.error)}",
            f"  recording: {fmt_err(self.source_error)}",
        ]
        if self.mismatch:
            lines.append(f"  MISMATCH:  {self.mismatch.get('message')}")
        if self.stopped_at_end:
            lines.append(
                "  note: the code got past the end of the recording; stopped there "
                "(the recorded responses no longer make it fail)"
            )
        if self.unconsumed_steps:
            lines.append(
                f"  note: the run finished with {self.unconsumed_steps} recorded step(s) unused"
            )
        if self.mode == "replay" and self.mismatch is None:
            lines.append(
                "  => reproduced the recording"
                if self.reproduced
                else "  => ended differently from the recording"
            )
        if self.new_run_id:
            lines.append(f"  new run:   {self.new_run_id} (live from step {self.switch_seq})")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- session


class Session:
    def __init__(
        self,
        mode: Mode | str,
        *,
        store: Store | None = None,
        own_store: bool = False,
        name: str = "run",
        source_run: Run | None = None,
        source_steps: list[Step] | None = None,
        strict: bool = True,
        from_step: int | None = None,
        overrides: dict[Any, Any] | None = None,
        model_override: str | None = None,
        metadata: dict[str, Any] | None = None,
        seed: int | None = None,
        redactor: Redactor | None = None,
        report_path: str | None = None,
        verbose: bool = False,
        stop_at_end: bool = False,
    ) -> None:
        self.mode = Mode(mode)
        if self.mode != Mode.RECORD and source_run is None:
            raise ValueError(f"{self.mode.value} needs a source run")
        if self.mode == Mode.BRANCH and from_step is None:
            raise ValueError("branch needs from_step")

        self.store = store
        self._own_store = own_store
        self.redactor = redactor or default_redactor()
        self.strict = strict
        self.from_step = from_step
        self.overrides = {int(k): v for k, v in (overrides or {}).items()}
        self.model_override = model_override
        self.source_run = source_run
        self.source_steps = sorted(source_steps or [], key=lambda s: s.seq)
        self.seed = seed
        self.report_path = report_path
        self.verbose = verbose
        # Regression tests: a fixed program often gets further than the recording does
        # (the recording stops where the bug crashed it). Reaching the end of the recording
        # then ends the run cleanly instead of being a mismatch.
        self.stop_at_end = stop_at_end
        self.stopped_at_end = False

        self._lock = threading.RLock()
        self._next_seq = 1
        self._cursor = 0
        self._served: set[int] = set()
        self._last_served_seq = 0
        self._live = self.mode == Mode.RECORD
        self._switch_seq: int | None = None
        self._finished = False

        self.mismatch: dict[str, Any] | None = None
        self.steps_replayed = 0
        self.steps_live = 0
        self.report: ReplayReport | None = None
        self.run: Run | None = None

        if self.mode in (Mode.RECORD, Mode.BRANCH):
            if self.store is None:
                self.store = Store()
                self._own_store = True
            meta = dict(metadata or {})
            if self.mode == Mode.BRANCH and model_override:
                meta["model_override"] = model_override
            if self.mode == Mode.BRANCH and self.overrides:
                meta["overridden_steps"] = sorted(self.overrides)
            self.run = Run(
                id=new_run_id(),
                name=name,
                mode=self.mode.value,
                created_at=time.time(),
                parent_run_id=source_run.id if source_run else None,
                branch_from_step=from_step,
                seed=seed,
                command=_current_command(),
                cwd=os.getcwd(),
                metadata=meta,
            )
            self.store.insert_run(self.run)

    # ------------------------------------------------------------------ public

    @property
    def run_id(self) -> str | None:
        return self.run.id if self.run else None

    def run_step(
        self,
        kind: str,
        name: str,
        inputs: Any,
        call: Callable[[Any], Any],
        *,
        usage: UsageFn | None = None,
    ) -> Any:
        prep = self._prepare(kind, name, inputs)
        if prep.recorded is not None:
            return self._serve(prep.recorded)
        if prep.override is not _MISSING:
            return self._apply_override(prep)
        _start_clock(prep)
        token = _parent_seq.set(prep.seq)
        try:
            result = call(prep.inputs)
        except Exception as exc:
            self._complete(prep, error=exc)
            raise
        finally:
            _parent_seq.reset(token)
        self._complete(prep, result=result, usage=usage)
        return result

    async def arun_step(
        self,
        kind: str,
        name: str,
        inputs: Any,
        call: Callable[[Any], Awaitable[Any]],
        *,
        usage: UsageFn | None = None,
    ) -> Any:
        prep = self._prepare(kind, name, inputs)
        if prep.recorded is not None:
            return self._serve(prep.recorded)
        if prep.override is not _MISSING:
            return self._apply_override(prep)
        _start_clock(prep)
        token = _parent_seq.set(prep.seq)
        try:
            result = await call(prep.inputs)
        except Exception as exc:
            self._complete(prep, error=exc)
            raise
        finally:
            _parent_seq.reset(token)
        self._complete(prep, result=result, usage=usage)
        return result

    def finish(self, error: BaseException | None = None) -> ReplayReport | None:
        with self._lock:
            if self._finished:
                return self.report
            self._finished = True
            if self.mode == Mode.BRANCH and not self._live:
                # The run ended before reaching the branch point: keep only the history it
                # actually replayed (a run that crashed early must not look complete).
                self._go_live(self._end_of_served())

        err = self.redactor.redact(error_to_dict(error)) if error is not None else None
        status = "ok" if error is None else "error"
        if isinstance(error, ReplayMismatchError) and self.mismatch is None:
            self.mismatch = error.to_dict()

        if self.run is not None and self.store is not None:
            try:
                self.store.finish_run(
                    self.run.id, status=status, finished_at=time.time(), error=err
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"agentreplay: could not save run status: {exc}", stacklevel=2)

        if self.mode != Mode.RECORD:
            assert self.source_run is not None
            self.report = ReplayReport(
                mode=self.mode.value,
                source_run_id=self.source_run.id,
                source_name=self.source_run.name,
                source_status=self.source_run.status,
                source_error=self.source_run.error,
                status=status,
                error=err,
                steps_replayed=self.steps_replayed,
                steps_live=self.steps_live,
                unconsumed_steps=0 if self._live else self._count_remaining(),
                mismatch=self.mismatch,
                new_run_id=self.run.id if self.run else None,
                switch_seq=self._switch_seq,
                stopped_at_end=self.stopped_at_end,
            )
            if self.report_path:
                Path(self.report_path).write_text(
                    json.dumps(self.report.to_dict(), indent=2, default=str), encoding="utf-8"
                )
            if self.verbose:
                print("\n[agentreplay] " + self.report.describe(), file=sys.stderr)

        if self._own_store and self.store is not None:
            self.store.close()
        return self.report

    # ----------------------------------------------------------------- engine

    def _prepare(self, kind: str, name: str, inputs: Any) -> _Prepared:
        parent = _parent_seq.get()
        inputs_json = self.redactor.redact(to_jsonable(inputs))
        fp = fingerprint(kind, name, inputs_json)

        with self._lock:
            if not self._live:
                nxt = self._peek()
                branch_point_reached = self.mode == Mode.BRANCH and (
                    nxt is None or nxt.seq >= (self.from_step or 0)
                )
                if branch_point_reached:
                    self._go_live(nxt.seq if nxt else self._last_source_seq() + 1)
                else:
                    self._check_match(nxt, kind, name, inputs_json, fp)
                    assert nxt is not None
                    self._cursor += 1
                    self._served.add(nxt.seq)
                    self._last_served_seq = nxt.seq
                    self.steps_replayed += 1
                    return _Prepared(
                        nxt.seq, parent, kind, name, inputs, inputs_json, fp, recorded=nxt
                    )

            call_inputs = inputs
            if (
                self.mode == Mode.BRANCH
                and kind == "llm"
                and self.model_override
                and isinstance(inputs, dict)
                and "model" in inputs
            ):
                call_inputs = {**inputs, "model": self.model_override}
                inputs_json = self.redactor.redact(to_jsonable(call_inputs))
                fp = fingerprint(kind, name, inputs_json)

            seq = self._next_seq
            self._next_seq += 1
            override = self.overrides.get(seq, _MISSING) if self.mode == Mode.BRANCH else _MISSING
            return _Prepared(
                seq, parent, kind, name, call_inputs, inputs_json, fp, override=override
            )

    def _peek(self) -> Step | None:
        """The next recorded step the code should make, skipping children of served steps."""
        src = self.source_steps
        while self._cursor < len(src):
            step = src[self._cursor]
            if step.parent_seq is not None and step.parent_seq in self._served:
                self._served.add(step.seq)
                self._cursor += 1
                continue
            return step
        return None

    def _count_remaining(self) -> int:
        served = set(self._served)
        count = 0
        for step in self.source_steps[self._cursor :]:
            if step.parent_seq is not None and step.parent_seq in served:
                served.add(step.seq)
                continue
            count += 1
        return count

    def _end_of_served(self) -> int:
        """First seq after the last served step and everything nested inside it."""
        if not self._last_served_seq:
            return 1
        inside = {self._last_served_seq}
        end = self._last_served_seq
        for step in self.source_steps:
            if step.parent_seq in inside:
                inside.add(step.seq)
                end = max(end, step.seq)
        return end + 1

    def _last_source_seq(self) -> int:
        return self.source_steps[-1].seq if self.source_steps else 0

    def _go_live(self, switch_seq: int) -> None:
        self._live = True
        self._switch_seq = switch_seq
        self._next_seq = switch_seq
        if self.run is not None and self.store is not None:
            prefix = [
                dataclasses.replace(s, run_id=self.run.id)
                for s in self.source_steps
                if s.seq < switch_seq
            ]
            self.store.insert_steps(prefix)

    def _check_match(
        self, expected: Step | None, kind: str, name: str, inputs_json: Any, fp: str
    ) -> None:
        actual = {"kind": kind, "name": name, "inputs": inputs_json, "fingerprint": fp}
        if expected is None:
            if self.stop_at_end:
                self.stopped_at_end = True
                raise RecordingExhausted(
                    f"Reached the end of the recording at a call to {kind} '{name}'."
                )
            raise self._mismatch(
                f"The code called {kind} '{name}', but the recording has no more steps. "
                "The run is making more calls than it did when it was recorded.",
                None,
                None,
                actual,
            )
        exp = {
            "seq": expected.seq,
            "kind": expected.kind,
            "name": expected.name,
            "inputs": expected.inputs,
            "fingerprint": expected.fingerprint,
        }
        if expected.kind != kind or expected.name != name:
            raise self._mismatch(
                f"Step {expected.seq}: the recording has {expected.kind} '{expected.name}', "
                f"but the code called {kind} '{name}'.",
                expected.seq,
                exp,
                actual,
            )
        if self.strict and expected.fingerprint != fp:
            diff = text_diff(expected.inputs, inputs_json, "recorded inputs", "actual inputs")
            raise self._mismatch(
                f"Step {expected.seq}: {kind} '{name}' was called with different inputs than "
                f"in the recording. Use loose matching (--loose / strict=False) to match calls "
                f"by name only.\n{diff}",
                expected.seq,
                exp,
                actual,
            )

    def _mismatch(
        self,
        message: str,
        seq: int | None,
        expected: dict[str, Any] | None,
        actual: dict[str, Any],
    ) -> ReplayMismatchError:
        err = ReplayMismatchError(message, seq=seq, expected=expected, actual=actual)
        if self.mismatch is None:
            # Keep the first one even if user code catches the exception and carries on.
            self.mismatch = err.to_dict()
        return err

    @staticmethod
    def _serve(step: Step) -> Any:
        if step.error is not None:
            raise error_from_dict(step.error)
        return from_jsonable(step.output)

    def _apply_override(self, prep: _Prepared) -> Any:
        _start_clock(prep)
        value = from_jsonable(prep.override)
        if isinstance(value, dict) and not isinstance(value, AttrDict):
            # Overrides come from JSON; allow `resp.content[0].text` style access too.
            value = AttrDict.wrap(value)
        if isinstance(value, BaseException):
            self._complete(prep, error=value, overridden=True)
            raise value
        self._complete(prep, result=value, overridden=True)
        return value

    def _complete(
        self,
        prep: _Prepared,
        *,
        result: Any = None,
        error: BaseException | None = None,
        usage: UsageFn | None = None,
        overridden: bool = False,
    ) -> None:
        latency_ms = (time.perf_counter() - prep.t0) * 1000 if prep.t0 else 0.0
        with self._lock:
            self.steps_live += 1
        if self.run is None or self.store is None:
            return
        try:
            model = None
            if prep.kind == "llm" and isinstance(prep.inputs, dict):
                model = prep.inputs.get("model")
            in_tok = out_tok = None
            if error is None and usage is not None:
                with suppress(Exception):
                    in_tok, out_tok = usage(result)
            step = Step(
                run_id=self.run.id,
                seq=prep.seq,
                parent_seq=prep.parent_seq,
                kind=prep.kind,
                name=prep.name,
                fingerprint=prep.fingerprint,
                inputs=prep.inputs_json,
                output=self.redactor.redact(to_jsonable(result)) if error is None else None,
                error=self.redactor.redact(error_to_dict(error)) if error is not None else None,
                started_at=prep.started_at or time.time(),
                latency_ms=latency_ms,
                model=str(model) if model else None,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost_for(str(model) if model else None, in_tok, out_tok),
                meta={"overridden": True} if overridden else {},
            )
            self.store.insert_step(step)
        except Exception as exc:
            # Never break the user's agent because tracing failed.
            warnings.warn(f"agentreplay: could not save step {prep.seq}: {exc}", stacklevel=3)


# ------------------------------------------------------------------- call interception


def _start_clock(prep: _Prepared) -> None:
    prep.started_at = time.time()
    prep.t0 = time.perf_counter()


def execute(
    kind: str,
    name: str,
    inputs: Any,
    call: Callable[[Any], Any],
    *,
    usage: UsageFn | None = None,
) -> Any:
    """Run ``call(inputs)`` as a traced step. Without an active session it just calls it."""
    session = current_session()
    if session is None:
        return call(inputs)
    return session.run_step(kind, name, inputs, call, usage=usage)


async def aexecute(
    kind: str,
    name: str,
    inputs: Any,
    call: Callable[[Any], Awaitable[Any]],
    *,
    usage: UsageFn | None = None,
) -> Any:
    session = current_session()
    if session is None:
        return await call(inputs)
    return await session.arun_step(kind, name, inputs, call, usage=usage)


# ------------------------------------------------------------------------- activation


@contextmanager
def _activate(session: Session) -> Iterator[Session]:
    global _global_session
    token = _current.set(session)
    with _global_lock:
        previous = _global_session
        _global_session = session
    try:
        yield session
    except RecordingExhausted:
        # Stop-at-end replay: the run ends cleanly where the recording ends.
        session.finish()
    except SystemExit as exc:
        session.finish(None if exc.code in (0, None) else exc)
        raise
    except BaseException as exc:
        session.finish(exc)
        raise
    else:
        session.finish()
    finally:
        _current.reset(token)
        with _global_lock:
            _global_session = previous


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _session_from_env(
    name: str,
    metadata: dict[str, Any] | None,
    db: str | os.PathLike[str] | None,
    seed_random: bool,
) -> Session:
    """Build the session ``record()`` should use, honouring AGENTREPLAY_* variables.

    The CLI replays a program by re-running it with these variables set, so an unchanged
    script that calls ``record()`` is recorded, replayed or branched depending on how it
    was started.
    """
    mode = os.environ.get("AGENTREPLAY_MODE", "record").strip().lower() or "record"
    store = Store(db) if db else None

    if mode == "record":
        seed = random.SystemRandom().randrange(2**32)
        if seed_random:
            random.seed(seed)
        return Session(
            Mode.RECORD,
            store=store,
            own_store=store is not None,
            name=name,
            metadata=metadata,
            seed=seed,
        )

    source_ref = os.environ.get("AGENTREPLAY_SOURCE") or os.environ.get("AGENTREPLAY_RUN")
    if not source_ref:
        raise AgentReplayError(
            f"AGENTREPLAY_MODE={mode} needs AGENTREPLAY_RUN (a run id) or AGENTREPLAY_SOURCE "
            "(a .json run file)"
        )
    source_run, source_steps = load_source(source_ref, store)
    if seed_random and source_run.seed is not None:
        random.seed(source_run.seed)
    report_path = os.environ.get("AGENTREPLAY_REPORT")

    if mode == "replay":
        if store is not None:
            store.close()
        return Session(
            Mode.REPLAY,
            name=name,
            source_run=source_run,
            source_steps=source_steps,
            strict=_env_flag("AGENTREPLAY_STRICT", True),
            seed=source_run.seed,
            report_path=report_path,
            verbose=True,
            stop_at_end=_env_flag("AGENTREPLAY_STOP_AT_END", False),
        )
    if mode == "branch":
        from_step = int(os.environ["AGENTREPLAY_FROM_STEP"])
        overrides = json.loads(os.environ.get("AGENTREPLAY_OVERRIDES") or "{}")
        return Session(
            Mode.BRANCH,
            store=store,
            own_store=store is not None,
            name=os.environ.get("AGENTREPLAY_BRANCH_NAME") or source_run.name,
            source_run=source_run,
            source_steps=source_steps,
            strict=_env_flag("AGENTREPLAY_STRICT", True),
            from_step=from_step,
            overrides=overrides,
            model_override=os.environ.get("AGENTREPLAY_MODEL") or None,
            metadata={**source_run.metadata, **(metadata or {})},
            seed=source_run.seed,
            report_path=report_path,
            verbose=True,
        )
    raise AgentReplayError(f"Unknown AGENTREPLAY_MODE {mode!r}; use record, replay or branch")


# --------------------------------------------------------------------------- public API


@contextmanager
def record(
    name: str = "run",
    *,
    metadata: dict[str, Any] | None = None,
    db: str | os.PathLike[str] | None = None,
    seed_random: bool = True,
) -> Iterator[Session]:
    """Record every traced call made inside the block as one run.

    If the program was started by ``agentreplay replay`` or ``agentreplay branch``, the same
    block replays or branches instead, so your code does not need to change.

    ``seed_random`` seeds Python's ``random`` module with a recorded seed so code that uses
    it behaves the same on replay.
    """
    existing = current_session()
    if existing is not None:  # nested record(): join the active run
        yield existing
        return
    session = _session_from_env(name, metadata, db, seed_random)
    with _activate(session) as active:
        yield active


@contextmanager
def replay(
    source: str | os.PathLike[str],
    *,
    strict: bool = True,
    db: str | os.PathLike[str] | None = None,
    seed_random: bool = True,
    stop_at_end: bool = False,
) -> Iterator[Session]:
    """Replay a recorded run in-process. ``source`` is a run id, ``last`` or a .json file.

    After the block, ``session.report`` says whether the replay matched the recording.
    With ``stop_at_end=True``, code that makes more calls than were recorded stops quietly
    at the end of the recording instead of raising a mismatch (used by regression tests).
    """
    store = Store(db) if db else None
    try:
        run, steps = load_source(str(source), store)
    finally:
        if store is not None:
            store.close()
    if seed_random and run.seed is not None:
        random.seed(run.seed)
    session = Session(
        Mode.REPLAY,
        name=run.name,
        source_run=run,
        source_steps=steps,
        strict=strict,
        seed=run.seed,
        stop_at_end=stop_at_end,
    )
    with _activate(session) as active:
        yield active


@contextmanager
def branch(
    source: str | os.PathLike[str],
    from_step: int,
    *,
    overrides: dict[int, Any] | None = None,
    model: str | None = None,
    name: str | None = None,
    strict: bool = True,
    db: str | os.PathLike[str] | None = None,
    seed_random: bool = True,
) -> Iterator[Session]:
    """Replay ``source`` up to ``from_step``, then run live and save a new linked run.

    ``overrides`` maps step numbers to the value that step should return instead of calling
    the real function (pass an exception instance to make it raise). ``model`` replaces the
    ``model`` argument of every live LLM call.
    """
    store = Store(db) if db else Store()
    run, steps = load_source(str(source), store)
    if seed_random and run.seed is not None:
        random.seed(run.seed)
    session = Session(
        Mode.BRANCH,
        store=store,
        own_store=True,
        name=name or run.name,
        source_run=run,
        source_steps=steps,
        strict=strict,
        from_step=from_step,
        overrides={k: to_jsonable(v) for k, v in (overrides or {}).items()},
        model_override=model,
        metadata=dict(run.metadata),
        seed=run.seed,
    )
    with _activate(session) as active:
        yield active


# ----------------------------------------------------------------- non-determinism


def capture(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` as a recorded step so its result is the same on replay.

    Use it for anything non-deterministic that is not an LLM or tool call: the current time,
    random ids, reading a file that may change, and so on.
    """
    return execute(
        "capture", name, {"args": list(args), "kwargs": kwargs}, lambda _i: fn(*args, **kwargs)
    )


def now() -> float:
    """``time.time()``, recorded."""
    return float(capture("time.time", time.time))


def uuid4() -> _uuid.UUID:
    """``uuid.uuid4()``, recorded."""
    value = capture("uuid.uuid4", _uuid.uuid4)
    return value if isinstance(value, _uuid.UUID) else _uuid.UUID(str(value))
