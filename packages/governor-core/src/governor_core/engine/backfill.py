"""The engine's side of backfill: an import of another system's runs (plan 4.6).

:class:`HistoryImporter` runs one :class:`~governor_core.memory_import.ImportRequest`:

1. the domain's history reader reads every source run (pure; an unreadable
   one refuses the whole request before anything is launched), and the
   sources must agree on their input;
2. the engine **inspects** that input as it starts a run: it launches the
   domain's tool servers with the request's launch options under a fresh
   inspection run id and an engine token, runs the domain's preflight, and
   removes them. Preflight's ``memory_scope`` is the scope, the same one a
   new run on that input gets; a halt or no scope stores nothing;
3. each source's facts go into the outbox under its own run id
   (``<run_id>/import/<n>``, so an import repeated stores nothing new), and
   the publisher delivers them under an engine token for the scope, through
   the gateway, so memory-service redacts and triages each one.

The inspection is the only call to a tool server; the facts are never
shown to one.
"""

from __future__ import annotations

import secrets
from collections.abc import Awaitable, Callable
from datetime import datetime

from governor_core.budget import utc_now
from governor_core.engine.memory import EngineMemory
from governor_core.engine_policy import Halt, PreflightResult
from governor_core.memory_import import (
    IMPORT_LABEL,
    HistoryFormatError,
    HistoryReader,
    ImportedRun,
    ImportedSource,
    ImportReport,
    ImportRequest,
)
from governor_core.types.json import JsonObject

__all__ = ["HistoryImporter", "ImportRefusedError", "Inspect", "inspection_run_id"]

type Inspect = Callable[[str, JsonObject, JsonObject], Awaitable[PreflightResult]]
"""``(run_id, launch_options, parameters)`` to the domain's preflight result on a launched instance."""


class ImportRefusedError(ValueError):
    """The request cannot be imported as it stands (a source the reader cannot read,
    sources on different inputs). Nothing was launched or stored."""


def inspection_run_id(clock: Callable[[], datetime] = utc_now) -> str:
    """A fresh run id for one import's inspection instance."""
    return f"import-{clock():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


class HistoryImporter:
    """Runs imports for one domain. Built by the workflow engine, which owns ``inspect``."""

    def __init__(
        self,
        *,
        reader: HistoryReader,
        inspect: Inspect,
        memory: EngineMemory,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._reader = reader
        self._inspect = inspect
        self._memory = memory
        self._clock = clock

    def read(self, request: ImportRequest) -> tuple[ImportedRun, ...]:
        """Every source as the reader makes it. Raises :class:`ImportRefusedError`."""
        runs: list[ImportedRun] = []
        for source in request.sources:
            try:
                runs.append(self._reader.read_history(source))
            except HistoryFormatError as exc:
                raise ImportRefusedError(f"{source.name}: {exc}") from exc
        ids = [run.run_id for run in runs]
        if len(set(ids)) != len(ids):
            raise ImportRefusedError("two sources map to the same run id")
        inputs = {run.dataset for run in runs if run.dataset is not None}
        if len(inputs) > 1:
            raise ImportRefusedError(
                "the sources ran on different inputs "
                f"({', '.join(sorted(inputs)[:5])}); import each input on its own"
            )
        return tuple(runs)

    async def run(self, request: ImportRequest, *, run_id: str | None = None) -> ImportReport:
        """Import ``request``, inspecting under ``run_id`` (a fresh one when omitted).

        Raises :class:`ImportRefusedError`, or the outbox's error.
        """
        runs = self.read(request)
        run_id = run_id or inspection_run_id(self._clock)
        parameters: JsonObject = {**runs[0].parameters, **request.parameters}
        preflight = await self._inspect(run_id, request.launch_options, parameters)
        if isinstance(preflight, Halt):
            return ImportReport(
                inspection_run_id=run_id, halted=preflight.reason, detail=dict(preflight.detail)
            )
        scope = preflight.memory_scope
        if scope is None:
            return ImportReport(inspection_run_id=run_id)
        imported = []
        for source, run in zip(request.sources, runs, strict=True):
            keys = await self._memory.enqueue(run.run_id, IMPORT_LABEL, run.facts, scope, 0)
            imported.append(
                ImportedSource(
                    source=source.name,
                    run_id=run.run_id,
                    facts=len(keys),
                    keys=keys,
                )
            )
        return ImportReport(
            inspection_run_id=run_id,
            mem_scope=scope.claim(self._memory.domain),
            source_hash=scope.source_hash,
            imported=tuple(imported),
        )
