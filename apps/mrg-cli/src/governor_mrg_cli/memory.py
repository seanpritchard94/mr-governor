"""``mrg memory import``: send GOVERNOR's finished runs to the engine as memories (plan 4.6).

Each directory is one run's ``results/<run>/`` directory. ``mrg`` reads its
top-level JSON and JSON-lines files (``summary.json``, ``audit.jsonl`` and
the like; never the out-of-fold arrays or logs) and sends them, with the
launch options that name the same data in the stack's datasets volume, to
the engine's ``POST /memory/imports``. The engine does the rest: the domain
reads the files, ds-tools inspects the data for the scope, and the facts go
through the engine's outbox, so memory-service redacts and triages each.
``mrg`` only reads the directories: it never writes to them.

All directories of one command must be runs on the same data, since one
launch inspects it. More than :data:`~governor_core.memory_import.MAX_SOURCES`
are sent in several requests.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

from governor_core.memory_import import (
    MAX_HISTORY_FILE,
    MAX_SOURCES,
    SOURCE_NAME_PATTERN,
    HistorySource,
    ImportReport,
    ImportRequest,
)
from governor_core.types.json import JsonObject
from governor_mrg_cli.client import EngineClient

__all__ = ["SUFFIXES", "SourceError", "import_history", "read_source"]

SUFFIXES: Final = frozenset({".json", ".jsonl"})
"""The files of a results directory that are sent."""


class SourceError(Exception):
    """A directory cannot be sent (missing, unreadable, or a name the engine refuses)."""


@dataclass(frozen=True, slots=True)
class ReadSource:
    source: HistorySource
    skipped: tuple[str, ...]
    """Files left out, each with the reason."""


def read_source(directory: Path) -> ReadSource:
    """One results directory's JSON files, by name. Raises :class:`SourceError`."""
    if not directory.is_dir():
        raise SourceError(f"{directory} is not a directory")
    name = directory.resolve().name
    if not re.fullmatch(SOURCE_NAME_PATTERN, name):
        raise SourceError(f"{directory}: the directory name {name!r} is not a run name")
    files: dict[str, str] = {}
    skipped: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.suffix not in SUFFIXES or path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > MAX_HISTORY_FILE:
            skipped.append(f"{path.name} (larger than {MAX_HISTORY_FILE} bytes)")
            continue
        try:
            files[path.name] = path.read_text("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            skipped.append(f"{path.name} ({exc})")
    if not files:
        raise SourceError(f"{directory} has no JSON files to import")
    return ReadSource(HistorySource(name=name, files=files), tuple(skipped))


def _print_report(report: ImportReport, out: TextIO) -> None:
    if report.halted is not None:
        print(
            f"inspection {report.inspection_run_id} halted: {report.halted} {report.detail}",
            file=out,
        )
        return
    if report.mem_scope is None:
        print(f"inspection {report.inspection_run_id} found no memory scope", file=out)
        return
    print(f"scope {report.mem_scope} (inspection {report.inspection_run_id})", file=out)
    for item in report.imported:
        print(f"  {item.source}: {item.facts} facts as {item.run_id}", file=out)


async def import_history(
    client: EngineClient,
    directories: Sequence[Path],
    *,
    launch_options: JsonObject,
    parameters: JsonObject,
    out: TextIO,
) -> bool:
    """Import ``directories`` over ``client`` (already open); whether every source's facts
    were stored. Raises ``SourceError``, and ``ValidationError`` for sources that
    cannot be sent together (two with one name)."""
    sources: list[HistorySource] = []
    for directory in directories:
        read = read_source(directory)
        for note in read.skipped:
            print(f"{directory}: skipped {note}", file=out)
        sources.append(read.source)
    requests = [
        ImportRequest(
            sources=tuple(sources[start : start + MAX_SOURCES]),
            launch_options=launch_options,
            parameters=parameters,
        )
        for start in range(0, len(sources), MAX_SOURCES)
    ]
    stored = True
    for request in requests:
        report = await client.import_history(request)
        _print_report(report, out)
        stored = stored and report.mem_scope is not None and report.halted is None
    return stored
