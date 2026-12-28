"""Backfill: memories from runs of another system, imported through the engine (plan 4.6).

``mrg memory import`` reads finished runs of GOVERNOR (the system being
migrated) from its ``results/`` directories and sends their files to the
engine, which turns them into memories, so mr-governor starts with history.
The core owns the moving parts and the domain owns the meaning, as for every
memory (architecture 7.5):

- the domain's **history reader** (:class:`HistoryReader`, an optional
  interface of its :class:`~governor_core.memory_policy.MemoryPolicy`) turns
  one source run's files into an :class:`ImportedRun`: the run id its facts
  are filed under, the run parameters that inspect its data, and the
  distilled facts. It is pure, like the rest of the policy;
- the **scope** comes from the domain's own preflight on a launched
  instance of its tool servers, with the request's launch options (the
  same data the source run used), exactly as for a new run, so imported
  facts land where a new run on that data recalls;
- the engine stores the facts in its **outbox** under the source run's id,
  and the publisher delivers them to memory-service under an engine token
  for that scope, so each passes redaction and triage like any other write.

Imported keys are ``<run_id>/import/<n>``, with ``run_id`` derived from the
source run's name, so importing the same run again stores nothing new.

These are the values only; :class:`~governor_core.engine.backfill.HistoryImporter`
runs an import.
"""

from __future__ import annotations

import re
from typing import Final, Protocol, Self, runtime_checkable

from pydantic import Field, NonNegativeInt, model_validator

from governor_core.memory_policy import MemoryFact
from governor_core.types.base import FrozenModel
from governor_core.types.ids import RUN_ID_PATTERN, RunId
from governor_core.types.json import JsonObject

__all__ = [
    "IMPORT_LABEL",
    "MAX_HISTORY_FILE",
    "MAX_IMPORT_BYTES",
    "MAX_IMPORTED_FACTS",
    "MAX_SOURCES",
    "SOURCE_NAME_PATTERN",
    "HistoryFormatError",
    "HistoryReader",
    "HistorySource",
    "ImportReport",
    "ImportRequest",
    "ImportedRun",
    "ImportedSource",
    "history_run_id",
]

IMPORT_LABEL: Final = "import"
"""The phase part of an imported fact's idempotency key (``<run_id>/import/<n>``)."""

SOURCE_NAME_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"
"""A source run's name: its results directory's name, path-safe."""

MAX_HISTORY_FILE: Final = 4 * 1024 * 1024
"""The most characters one source file may hold."""

MAX_IMPORT_BYTES: Final = 32 * 1024 * 1024
"""The largest import request the engine reads, as JSON; ``mrg`` splits its requests to fit."""

MAX_SOURCES: Final = 20
"""The most source runs one import request may carry."""

MAX_IMPORTED_FACTS: Final = 64
"""The most facts one source run may contribute."""

_FILE_NAME: Final = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"


class HistoryFormatError(ValueError):
    """A source run's files are not what the domain's history reader understands."""


def history_run_id(origin: str, name: str) -> str:
    """The run id an imported run's facts are filed under: ``<origin>-<name>``.

    Characters a run id cannot hold become ``-``, and the id is cut to the
    longest run id, so the same source run always maps to the same id.
    """
    raw = re.sub(r"[^A-Za-z0-9._-]", "-", f"{origin}-{name}")[:128]
    if not re.fullmatch(RUN_ID_PATTERN, raw):
        raise HistoryFormatError(f"cannot make a run id from {origin!r} and {name!r}")
    return raw


class HistorySource(FrozenModel):
    """One source run as ``mrg`` read it: its name and its files' text, by file name."""

    name: str = Field(pattern=SOURCE_NAME_PATTERN)
    files: dict[str, str] = Field(max_length=32)

    @model_validator(mode="after")
    def _files_fit(self) -> Self:
        for name, text in self.files.items():
            if not re.fullmatch(_FILE_NAME, name):
                raise ValueError(f"not a file name: {name[:120]!r}")
            if len(text) > MAX_HISTORY_FILE:
                raise ValueError(f"{name} is larger than {MAX_HISTORY_FILE} characters")
        return self


class ImportedRun(FrozenModel):
    """What a history reader made of one source run."""

    run_id: RunId
    """The id its facts are filed under (:func:`history_run_id`); keys start with it."""
    dataset: str | None = Field(default=None, max_length=1000)
    """What the source run says its input was, so one request's sources can be
    checked to share it; ``None`` when it does not say."""
    parameters: JsonObject = Field(default_factory=dict)
    """Run parameters for the domain's preflight, which inspects the data and
    returns the scope (for data science, the target column)."""
    facts: tuple[MemoryFact, ...] = Field(max_length=MAX_IMPORTED_FACTS)


@runtime_checkable
class HistoryReader(Protocol):
    """A memory policy that can read another system's finished runs (optional)."""

    def read_history(self, source: HistorySource) -> ImportedRun:
        """The run id, parameters and facts of ``source``. Raises :class:`HistoryFormatError`."""
        ...


class ImportRequest(FrozenModel):
    """``POST /memory/imports``: source runs on one input, and how to launch on it."""

    sources: tuple[HistorySource, ...] = Field(min_length=1, max_length=MAX_SOURCES)
    launch_options: JsonObject = Field(default_factory=dict)
    """The domain's launch options for the instance that inspects the input
    (for data science, where the dataset is in the datasets volume)."""
    parameters: JsonObject = Field(default_factory=dict)
    """Overrides the reader's run parameters (for data science, ``dataset_id``)."""

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("each source run may appear once")
        return self


class ImportedSource(FrozenModel):
    """One source run's facts, as they went into the outbox."""

    source: str
    run_id: str
    facts: NonNegativeInt
    keys: tuple[str, ...] = ()


class ImportReport(FrozenModel):
    """What an import did.

    ``imported`` is empty when the inspection halted (``halted`` says why,
    with ``detail``) or found no scope (``mem_scope`` is ``None``): then
    nothing was stored.
    """

    inspection_run_id: str
    mem_scope: str | None = None
    source_hash: str | None = None
    halted: str | None = None
    detail: JsonObject = Field(default_factory=dict)
    imported: tuple[ImportedSource, ...] = ()
