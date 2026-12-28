"""Runs behind the run API: submit, status, cancel and each run's event stream.

Phase 1 runs one run at a time (plan section 5, Phase 1's refinements), so a
submit while a run is active is refused. Each run keeps its event history,
so an event stream that connects late replays it from the start.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from pydantic import Field

from governor_core.budget import utc_now
from governor_core.engine import FAILED, RunRequest, RunResult
from governor_core.engine.backfill import inspection_run_id
from governor_core.events import DomainEvent, EventBus, RunFinished
from governor_core.memory_import import ImportReport, ImportRequest
from governor_core.ports.run_store import RunStoreReader, StoredRef, StoreTree
from governor_core.types.base import FrozenModel
from governor_core.types.ids import RunId
from governor_core.types.json import JsonObject
from governor_engine.records import AuditRecorder

__all__ = [
    "Engine",
    "ImportUnavailableError",
    "Importer",
    "RunBusyError",
    "RunExistsError",
    "RunManager",
    "RunStatus",
    "RunView",
    "SHARED_TREES",
    "SubmitRequest",
    "UnknownRunError",
]

_log = logging.getLogger(__name__)


SHARED_TREES = frozenset({StoreTree.RECORDS, StoreTree.ARTIFACTS})
"""The run-store trees the run API serves. Checkpoints are pickles a tool
server reads after checking their hash, so the API never hands them out."""


class RunStatus(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"


class SubmitRequest(FrozenModel):
    """The run API's submit body. ``run_id`` is generated when omitted."""

    run_id: RunId | None = None
    launch_options: JsonObject = Field(default_factory=dict)
    parameters: JsonObject = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    resume: bool = True
    restart_from: str | None = Field(default=None, min_length=1)


class RunView(FrozenModel):
    run_id: str
    status: RunStatus
    submitted_at: datetime
    result: RunResult | None = None


class RunBusyError(Exception):
    """A run is already active."""


class RunExistsError(RunBusyError):
    """The run id is taken, here or in the run store."""


class UnknownRunError(KeyError):
    pass


class ImportUnavailableError(Exception):
    """The engine cannot import history: no memory outbox, or a domain with no history reader."""


@dataclass(slots=True)
class _Run:
    request: RunRequest
    submitted_at: datetime
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[DomainEvent] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[RunResult] | None = None
    result: RunResult | None = None


class Engine(Protocol):
    """What the manager needs of :class:`~governor_core.engine.WorkflowEngine`."""

    async def run(self, request: RunRequest, cancel: asyncio.Event | None = None) -> RunResult: ...


class Importer(Protocol):
    """What the manager needs of :class:`~governor_core.engine.backfill.HistoryImporter`."""

    async def run(self, request: ImportRequest, *, run_id: str | None = None) -> ImportReport: ...


def new_run_id(clock: Callable[[], datetime] = utc_now) -> str:
    return f"run-{clock():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


class RunManager:
    """Starts runs on the engine and keeps their status and events."""

    def __init__(
        self,
        engine: Engine,
        bus: EventBus,
        recorder: AuditRecorder,
        store: RunStoreReader,
        *,
        importer: Importer | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._engine = engine
        self._importer = importer
        self._recorder = recorder
        self._store = store
        self._clock = clock
        self._runs: dict[str, _Run] = {}
        self._active: str | None = None
        bus.subscribe(DomainEvent, self._on_event)

    def _on_event(self, event: DomainEvent) -> None:
        run = self._runs.get(event.run_id)
        if run is None:
            return
        run.events.append(event)
        run.changed.set()

    async def submit(self, body: SubmitRequest) -> RunView:
        if self._active is not None:
            raise RunBusyError(f"run {self._active} is still running")
        run_id = body.run_id or new_run_id(self._clock)
        self._active = run_id  # held across the store check, so two submits cannot race
        try:
            await self._check_new(run_id)
        except BaseException:
            self._active = None
            raise
        request = RunRequest(
            run_id=run_id,
            launch_options=body.launch_options,
            parameters=body.parameters,
            models=body.models,
            resume=body.resume,
            restart_from=body.restart_from,
        )
        run = _Run(request=request, submitted_at=self._clock())
        self._runs[run_id] = run
        run.task = asyncio.get_running_loop().create_task(self._execute(run))
        return self.view(run_id)

    async def _check_new(self, run_id: str) -> None:
        """Refuse an id this process or the run store already knows: its records must not be overwritten."""
        if run_id in self._runs:
            raise RunExistsError(f"run {run_id} already exists")
        for tree in StoreTree:
            if run_id in await self._store.runs(tree):
                raise RunExistsError(f"run {run_id} already has {tree.value} in the run store")

    async def _execute(self, run: _Run) -> RunResult:
        run_id = run.request.run_id
        try:
            result = await self._engine.run(run.request, run.cancel)
        except Exception as exc:
            # The engine reports failed runs in its result; this is a defect in it.
            _log.exception("The engine raised for run %s", run_id)
            now = self._clock()
            result = RunResult(
                run_id=run_id,
                termination_reason=FAILED,
                error=f"{type(exc).__name__}: {exc}",
                started_at=run.submitted_at,
                finished_at=now,
            )
        run.result = result
        self._active = None
        try:
            await self._recorder.flush(run_id)
        except Exception:
            _log.exception("Could not write the audit log of %s", run_id)
        run.changed.set()
        return result

    @property
    def imports(self) -> bool:
        """Whether this manager can import history (plan 4.6)."""
        return self._importer is not None

    async def import_history(self, request: ImportRequest) -> ImportReport:
        """Import another system's runs (plan 4.6), holding the active slot while it inspects.

        The import launches the domain's tool servers as a run does, so it
        waits its turn like one: ``RunBusyError`` while a run is active.
        Raises ``ImportUnavailableError`` without an importer, and the
        importer's ``ImportRefusedError`` for a request it cannot import.
        """
        if self._importer is None:
            raise ImportUnavailableError(
                "this engine cannot import history: it needs a memory outbox and a domain "
                "whose memory policy reads history"
            )
        if self._active is not None:
            raise RunBusyError(f"run {self._active} is still running")
        run_id = inspection_run_id(self._clock)
        self._active = run_id
        try:
            return await self._importer.run(request, run_id=run_id)
        finally:
            self._active = None

    def _get(self, run_id: str) -> _Run:
        try:
            return self._runs[run_id]
        except KeyError:
            raise UnknownRunError(run_id) from None

    def view(self, run_id: str) -> RunView:
        run = self._get(run_id)
        return RunView(
            run_id=run_id,
            status=RunStatus.FINISHED if run.result is not None else RunStatus.RUNNING,
            submitted_at=run.submitted_at,
            result=run.result,
        )

    def cancel(self, run_id: str) -> RunView:
        self._get(run_id).cancel.set()
        return self.view(run_id)

    async def files(self, run_id: str, tree: StoreTree) -> tuple[str, ...]:
        """The names in one of the run's shared trees, from the run store.

        Read from the store, not this process, so a run an earlier engine
        process finished can still be fetched.
        """
        _check_shared(tree)
        return tuple(ref.name for ref in await self._store.list(run_id, tree))

    async def read_file(self, run_id: str, tree: StoreTree, name: str) -> bytes:
        """One entry of the run's shared trees. Raises ``EntryNotFoundError``."""
        _check_shared(tree)
        return await self._store.read(StoredRef(run_id=run_id, tree=tree, name=name))

    async def wait(self, run_id: str) -> RunResult:
        run = self._get(run_id)
        assert run.task is not None
        return await asyncio.shield(run.task)

    async def events(self, run_id: str) -> AsyncIterator[DomainEvent]:
        """Every event of the run, from the start, until it finished."""
        run = self._get(run_id)
        sent = 0
        while True:
            while sent < len(run.events):
                event = run.events[sent]
                sent += 1
                yield event
                if isinstance(event, RunFinished):
                    return
            if run.result is not None:
                return
            # No await between the checks above and the clear, so no event is missed.
            run.changed.clear()
            await run.changed.wait()


def _check_shared(tree: StoreTree) -> None:
    if tree not in SHARED_TREES:
        raise ValueError(f"the run API does not serve the {tree.value} tree")
