"""G6, the final-output guard (architecture 7.6, plan 6.5).

A run's final outputs are what leaves the system: the report (the run's
``domain_outcome``, which ``summary.json``, the run API and the run span
carry) and its artifacts. The engine screens them with a
:class:`~governor_core.ports.guard.Guard` at
:attr:`~governor_core.ports.guard.GuardPoint.FINAL_OUTPUT` (in the reference
stack, guard-service's G6 chain), after ``finalize`` and before the run's
result and records are written.

**Each domain says what to screen** (:class:`OutputGuard`, from
``DomainPack.output_guard()``): whether its outcome holds text worth
screening, and which artifacts, by name pattern. The core does the screening
(:class:`OutputScreen`), so every domain gets the same rules:

- **The report.** Every string value in the outcome is one item. A redaction
  replaces the string; a block, or a guard that fails, replaces it with
  :data:`WITHHELD_TEXT` (fail closed). Numbers, booleans and keys are left
  alone: keys are the domain's own names, and the rest carries no text.
- **Artifacts.** Each artifact whose name matches one of the domain's
  patterns is one item, as UTF-8 text. A redaction rewrites it in place. A
  block, a guard that fails, an artifact larger than ``max_artifact_bytes``
  or one that is not UTF-8 text is withheld: moved to the run's records under
  :data:`WITHHELD_PREFIX`, which the run API never serves, so an operator can
  still read it on the volume and nothing is lost.
- **Clearance.** The run's artifacts may be served only once the screen has
  cleared every one it had to (:data:`CLEARED_ENTRY`, written last). The
  engine deletes the marker as a run starts (:meth:`OutputScreen.reset`), and
  a store failure, a crash or a defect before the end leaves it absent, so
  the run API refuses the artifacts rather than serve any unscreened.
- **What was withheld** is kept too: the outcome as it was before screening
  goes to ``withheld/domain_outcome.json`` whenever anything in it was
  withheld or redacted. The :class:`OutputGuardReport` names each redacted or
  withheld item, and goes on the run's result.

Artifacts are written by the tool servers during the run, so the engine
screens them after they are written but before the run's result says it has
finished; the run API serves no artifact of a run that is still running, or
whose artifacts the screen has not cleared.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
from typing import Final

from pydantic import NonNegativeInt, PositiveInt

from governor_core.ports.guard import Allow, Block, Guard, GuardInput, GuardPoint, Redact, Verdict
from governor_core.ports.run_store import EntryNotFoundError, RunStore, StoredRef, StoreTree
from governor_core.types.base import FrozenModel
from governor_core.types.json import JsonObject, JsonValue

__all__ = [
    "CLEARED_ENTRY",
    "OUTCOME_ITEM",
    "WITHHELD_OUTCOME_ENTRY",
    "WITHHELD_PREFIX",
    "WITHHELD_TEXT",
    "OutputGuard",
    "OutputGuardReport",
    "OutputScreen",
    "is_withheld_entry",
]

_log = logging.getLogger(__name__)

WITHHELD_PREFIX: Final = "withheld/"
"""Where withheld outputs go in the run's records. The run API never serves it."""

WITHHELD_OUTCOME_ENTRY: Final = WITHHELD_PREFIX + "domain_outcome.json"
"""The outcome as ``finalize`` returned it, kept when screening changed it."""

CLEARED_ENTRY: Final = WITHHELD_PREFIX + "cleared.json"
"""Present only when the run's last screen cleared every artifact it had to."""

WITHHELD_TEXT: Final = "[withheld by the output guard]"
"""What replaces a string of the outcome that the output guard blocked."""

OUTCOME_ITEM: Final = "domain_outcome"
"""How report items are named in :class:`OutputGuardReport` (``domain_outcome.<path>``)."""

_CONCURRENCY: Final = 8
"""Items screened at once: enough to hide the guard's latency, few enough not to flood it."""


def is_withheld_entry(name: str) -> bool:
    """Whether a records entry holds withheld output, which the run API must not serve."""
    return name.startswith(WITHHELD_PREFIX)


class OutputGuard(FrozenModel):
    """A domain's G6: which of a run's final outputs the engine screens.

    ``screen_outcome`` screens every string in the run's ``domain_outcome``;
    a domain whose outcome holds only numbers and its own labels may turn it
    off. ``artifacts`` are ``fnmatch`` patterns over the run's artifact names
    (``*.md``, ``reports/*``); an artifact that matches none is not screened,
    which suits data files such as predictions. The default screens the
    outcome and no artifact.
    """

    screen_outcome: bool = True
    artifacts: tuple[str, ...] = ()
    max_artifact_bytes: PositiveInt = 200_000
    """A larger matching artifact is withheld unscreened: a guard cannot read it in time."""

    def screens_artifact(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in self.artifacts)


class OutputGuardReport(FrozenModel):
    """What the output guard did to one run's final outputs.

    ``redacted`` and ``withheld`` name report items as
    ``domain_outcome.<path>`` and artifacts by name.
    """

    screened: NonNegativeInt = 0
    redacted: tuple[str, ...] = ()
    withheld: tuple[str, ...] = ()
    failed: NonNegativeInt = 0
    """Items withheld because the guard could not give a verdict (fail closed)."""
    artifacts_cleared: bool = True
    """False when an artifact could be neither screened nor moved: none is served."""

    def merge(self, other: OutputGuardReport) -> OutputGuardReport:
        return OutputGuardReport(
            screened=self.screened + other.screened,
            redacted=self.redacted + other.redacted,
            withheld=self.withheld + other.withheld,
            failed=self.failed + other.failed,
            artifacts_cleared=self.artifacts_cleared and other.artifacts_cleared,
        )


type _Path = tuple[str | int, ...]
"""Where a string sits in the outcome: keys and list indexes, from the top."""


def _render(path: _Path) -> str:
    text = OUTCOME_ITEM
    for step in path:
        text += f"[{step}]" if isinstance(step, int) else f".{step}"
    return text


class OutputScreen:
    """Screens one run's final outputs with ``guard``, as ``spec`` asks."""

    def __init__(self, guard: Guard, store: RunStore, spec: OutputGuard) -> None:
        self._guard = guard
        self._store = store
        self._spec = spec

    async def _check(
        self, gate: asyncio.Semaphore, content: str, sub: str, output: str
    ) -> Verdict | None:
        async with gate:
            try:
                verdict = await self._guard.check(
                    GuardInput(
                        point=GuardPoint.FINAL_OUTPUT,
                        content=content,
                        sub=sub,
                        metadata={"output": output},
                    )
                )
            except Exception:
                # Fail closed: the item is withheld. The detail stays in the log.
                _log.warning("the output guard failed on %s", output, exc_info=True)
                return None
        checked: object = verdict
        if not isinstance(checked, Allow | Redact | Block):
            _log.warning("the output guard returned %r for %s", type(checked), output)
            return None
        return verdict

    async def outcome(
        self, run_id: str, sub: str, outcome: JsonObject
    ) -> tuple[JsonObject, OutputGuardReport]:
        """The outcome as it may leave the system, and what screening did to it."""
        if not self._spec.screen_outcome:
            return outcome, OutputGuardReport()
        found: list[tuple[_Path, str]] = []
        _strings(outcome, (), found)
        texts = [(path, text) for path, text in found if text.strip()]
        gate = asyncio.Semaphore(_CONCURRENCY)
        verdicts = await asyncio.gather(
            *(self._check(gate, text, sub, _render(path)) for path, text in texts)
        )
        replace: dict[_Path, str] = {}
        redacted: list[str] = []
        withheld: list[str] = []
        failed = 0
        for (path, text), verdict in zip(texts, verdicts, strict=True):
            match verdict:
                case Allow():
                    pass
                case Redact(content=content) if content != text:
                    replace[path] = content
                    redacted.append(_render(path))
                case Redact():
                    pass
                case Block() | None:
                    replace[path] = WITHHELD_TEXT
                    withheld.append(_render(path))
                    failed += verdict is None
        report = OutputGuardReport(
            screened=len(texts),
            redacted=tuple(redacted),
            withheld=tuple(withheld),
            failed=failed,
        )
        if not replace:
            return outcome, report
        # The original is kept where the API never serves it. If that fails,
        # the screened outcome still stands: losing the copy loses nothing
        # that may leave the system.
        try:
            await self._store.write(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=WITHHELD_OUTCOME_ENTRY),
                json.dumps(outcome, indent=2).encode(),
            )
        except Exception:
            _log.exception("could not keep run %s's unscreened outcome", run_id)
        screened = _replaced(outcome, (), replace)
        assert isinstance(screened, dict)
        return screened, report

    async def reset(self, run_id: str) -> None:
        """As a run starts: its artifacts are not cleared until its screen says so.

        Raises if an earlier clearance cannot be removed, so the run fails
        rather than leave a stale clearance over what it writes.
        """
        cleared = self._cleared(run_id)
        try:
            await self._store.read(cleared)
        except EntryNotFoundError:
            return
        await self._store.delete(cleared)

    async def artifacts(self, run_id: str, sub: str) -> OutputGuardReport:
        """Screen the run's artifacts that the domain names; rewrite or withhold them.

        Marks them cleared (:data:`CLEARED_ENTRY`) only when every one was
        screened and then kept, rewritten or moved.
        """
        total = OutputGuardReport()
        if self._spec.artifacts:
            try:
                listed = await self._store.list(run_id, StoreTree.ARTIFACTS)
            except Exception:
                # Nothing can be screened or moved, so none may be served.
                _log.exception("could not list run %s's artifacts", run_id)
                return OutputGuardReport(failed=1, artifacts_cleared=False)
            refs = [ref for ref in listed if self._spec.screens_artifact(ref.name)]
            gate = asyncio.Semaphore(_CONCURRENCY)
            for report in await asyncio.gather(
                *(self._artifact_or_failure(gate, ref, sub) for ref in refs)
            ):
                total = total.merge(report)
        if total.artifacts_cleared:
            try:
                await self._store.write(self._cleared(run_id), b"{}")
            except Exception:
                _log.exception("could not mark run %s's artifacts cleared", run_id)
                total = total.model_copy(update={"artifacts_cleared": False})
        return total

    @staticmethod
    def _cleared(run_id: str) -> StoredRef:
        return StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=CLEARED_ENTRY)

    async def _artifact_or_failure(
        self, gate: asyncio.Semaphore, ref: StoredRef, sub: str
    ) -> OutputGuardReport:
        try:
            return await self._artifact(gate, ref, sub)
        except Exception:
            # The store failed: the artifact may be neither screened nor moved.
            _log.exception("could not screen artifact %s", ref)
            return OutputGuardReport(screened=1, failed=1, artifacts_cleared=False)

    async def _artifact(
        self, gate: asyncio.Semaphore, ref: StoredRef, sub: str
    ) -> OutputGuardReport:
        data = await self._store.read(ref)
        text: str | None = None
        if len(data) <= self._spec.max_artifact_bytes:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = None
        if text is None:
            _log.warning("artifact %s cannot be screened: withheld", ref)
            await self._withhold(ref, data)
            return OutputGuardReport(screened=1, withheld=(ref.name,))
        if not text.strip():
            return OutputGuardReport(screened=1)
        verdict = await self._check(gate, text, sub, f"artifacts/{ref.name}")
        match verdict:
            case Redact(content=content) if content != text:
                await self._store.write(ref, content.encode("utf-8"))
                return OutputGuardReport(screened=1, redacted=(ref.name,))
            case Allow() | Redact():
                return OutputGuardReport(screened=1)
            case Block() | None:
                await self._withhold(ref, data)
                return OutputGuardReport(
                    screened=1, withheld=(ref.name,), failed=int(verdict is None)
                )

    async def _withhold(self, ref: StoredRef, data: bytes) -> None:
        """Move an artifact into the run's records under ``withheld/``: copy first, then delete."""
        kept = StoredRef(
            run_id=ref.run_id,
            tree=StoreTree.RECORDS,
            name=f"{WITHHELD_PREFIX}artifacts/{ref.name}",
        )
        await self._store.write(kept, data)
        await self._store.delete(ref)


def _strings(value: JsonValue, path: _Path, out: list[tuple[_Path, str]]) -> None:
    if isinstance(value, str):
        out.append((path, value))
    elif isinstance(value, dict):
        for key, inner in value.items():
            _strings(inner, (*path, key), out)
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            _strings(inner, (*path, index), out)


def _replaced(value: JsonValue, path: _Path, replace: dict[_Path, str]) -> JsonValue:
    if isinstance(value, str):
        return replace.get(path, value)
    if isinstance(value, dict):
        return {key: _replaced(inner, (*path, key), replace) for key, inner in value.items()}
    if isinstance(value, list):
        return [_replaced(inner, (*path, i), replace) for i, inner in enumerate(value)]
    return value
