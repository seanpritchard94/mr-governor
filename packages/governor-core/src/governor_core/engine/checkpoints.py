"""Checkpoint commits and the choice of where a run starts (plan 1.4).

Ported from GOVERNOR's ``CheckpointManager`` and the resume logic in
``runner.py``, on the ``RunStore`` port instead of one shared directory:

- ds-tools writes the ledger checkpoint into its own run's checkpoint tree
  (``save_checkpoint``) and returns its name and hash. The engine then
  **commits** it by writing the run's :class:`CheckpointIndex` to the run's
  records, which only the engine writes. Resume and restart consider only
  committed checkpoints, so a crash between the two writes never restores an
  unrecorded phase.
- The index holds the run's committed path (one :class:`Boundary` per
  committed visit, with the checkpoint taken after it), its attempt history,
  the latest checkpoint and the phase the run goes to next. A resumed run
  copies what it inherits into its own index, so every index stands alone.

:func:`plan_start` keeps GOVERNOR's rules:

- A candidate must match the run's fingerprint and goal and hold at least
  one committed visit. The most recently updated one wins.
- **Restart** from a named phase keeps the visits before it in lifecycle
  order, restores the checkpoint after the last one kept (or nothing when
  restarting from the first phase), and demotes later visits to attempt
  history (``CheckpointManager.split_at_phase``).
- **Resume** continues at the index's next phase and restores its latest
  checkpoint. A run that already reached a terminal state (no next phase)
  starts fresh, as ``get_resume_phase`` returning ``None`` did (review queue,
  open finding 6).

:func:`plan_prune` keeps disk use near GOVERNOR's, which overwrote one
checkpoint per lifecycle position (plan 1.9, review queue open finding 14).
ds-tools writes every visit's checkpoint under a new name
(``phase_<i>_<phase>/visit_<v>.pkl``, :data:`CHECKPOINT_NAME_PATTERN`), so a
crash mid-write never touches a committed checkpoint; the engine deletes what
the index no longer needs:

- **Within the run, after each commit:** every checkpoint in the run's tree
  that its index does not reference (on a backtrack, the demoted visits'
  checkpoints and the previous latest one; any file left by a crash between
  a save and its commit). Only names of the checkpoint form are deleted:
  another file a tool wrote in the tree is left alone.
- **Across runs, once, when the run ends:** for each phase the run's final
  index committed with its own checkpoint, a *finished* older run with the
  same fingerprint and goal loses its checkpoint for that phase. Waiting for
  the end means a phase committed and then demoted by a backtrack never
  costs the older run its copy. Every index that references a pruned
  checkpoint is rewritten without it (keeping its ``updated_at``) before the
  file is deleted, so no index ever names a missing file. A checkpoint that
  an unfinished run's index references is never pruned, and nothing is
  pruned across runs when another run's index could not be read.

The other runs' indexes are those read when the run started. That is sound
while one run executes at a time (Phase 1); concurrent runs need a lease on
the store first (review queue, Phase 1.9).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import AwareDatetime, Field, NonNegativeInt, field_validator

from governor_core.engine_policy import VisitRecord
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.ports.run_store import ENTRY_NAME_PATTERN, StoredRef, StoreTree
from governor_core.types.base import FrozenModel
from governor_core.types.ids import RunId

__all__ = [
    "CHECKPOINT_INDEX_ENTRY",
    "CHECKPOINT_NAME_PATTERN",
    "Boundary",
    "CheckpointIndex",
    "CheckpointRef",
    "EntryKey",
    "PrunePlan",
    "RestartError",
    "StartKind",
    "StartPoint",
    "checkpoint_name",
    "plan_prune",
    "plan_start",
]

CHECKPOINT_INDEX_ENTRY = "checkpoints.json"
"""The index's entry name in the run's records tree."""


type EntryKey = tuple[str, str]
"""A checkpoint's run id and entry name in that run's checkpoint tree."""


CHECKPOINT_NAME_PATTERN = r"^phase_\d+_[^/]+/visit_\d+\.pkl$"
"""The names :func:`checkpoint_name` makes. Pruning deletes only these."""


def checkpoint_name(phase_index: int, phase: str, visit: int) -> str:
    """The entry name of a visit's checkpoint, as ``save_checkpoint`` writes it."""
    return f"phase_{phase_index}_{phase}/visit_{visit}.pkl"


class CheckpointRef(FrozenModel):
    """A checkpoint ds-tools wrote: the run whose tree holds it, its name and hash."""

    run_id: RunId
    name: str = Field(pattern=ENTRY_NAME_PATTERN, max_length=512)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("name")
    @classmethod
    def _a_store_name(cls, name: str) -> str:
        # The same check as StoredRef's, so every reference can be read or deleted.
        StoredRef(run_id="x", tree=StoreTree.CHECKPOINTS, name=name)
        return name


class Boundary(FrozenModel):
    """One committed visit and the checkpoint taken after it."""

    phase_index: NonNegativeInt
    record: VisitRecord
    checkpoint: CheckpointRef | None = None

    @property
    def phase(self) -> str:
        return self.record.phase


class CheckpointIndex(FrozenModel):
    """A run's committed checkpoints. Written only by the engine."""

    run_id: RunId
    fingerprint: str = Field(min_length=1)
    goal: str | None = None
    committed: tuple[Boundary, ...] = ()
    attempts: tuple[VisitRecord, ...] = ()
    latest: CheckpointRef | None = None
    """The checkpoint after the run's last visit: what a resume restores."""
    next_phase: str | None = None
    """Where the run goes next. ``None`` once it reached a terminal state."""
    updated_at: AwareDatetime

    def references(self) -> frozenset[EntryKey]:
        """Every checkpoint this index names, as ``(run_id, name)``."""
        refs = [b.checkpoint for b in self.committed] + [self.latest]
        return frozenset((r.run_id, r.name) for r in refs if r is not None)

    def without(self, doomed: frozenset[EntryKey]) -> CheckpointIndex:
        """This index with every reference in ``doomed`` cleared."""

        def keep(ref: CheckpointRef | None) -> CheckpointRef | None:
            return None if ref is None or (ref.run_id, ref.name) in doomed else ref

        return self.model_copy(
            update={
                "committed": tuple(
                    b.model_copy(update={"checkpoint": keep(b.checkpoint)}) for b in self.committed
                ),
                "latest": keep(self.latest),
            }
        )


@dataclass(frozen=True, slots=True)
class PrunePlan:
    """What :func:`plan_prune` decided: rewrite these indexes first, then delete."""

    rewrites: tuple[CheckpointIndex, ...] = ()
    deletes: tuple[EntryKey, ...] = ()


class RestartError(ValueError):
    """A restart named an unknown phase, or there is nothing to restart from."""


class StartKind(StrEnum):
    FRESH = "fresh"
    RESUME = "resume"
    RESTART = "restart"


@dataclass(frozen=True, slots=True)
class StartPoint:
    """Where a run starts, and what it inherits."""

    kind: StartKind
    phase: str
    committed: tuple[Boundary, ...] = ()
    attempts: tuple[VisitRecord, ...] = ()
    restore: CheckpointRef | None = None
    source_run: str | None = None
    note: str = ""


def _matching(
    candidates: Sequence[CheckpointIndex], fingerprint: str, goal: str | None
) -> CheckpointIndex | None:
    found = [
        c for c in candidates if c.fingerprint == fingerprint and c.goal == goal and c.committed
    ]
    return max(found, key=lambda c: c.updated_at, default=None)


def plan_start(
    schema: LifecycleSchema,
    candidates: Sequence[CheckpointIndex],
    *,
    fingerprint: str | None,
    goal: str | None,
    resume: bool = True,
    restart_from: str | None = None,
) -> StartPoint:
    """Choose where a run starts. Raises :class:`RestartError` for an impossible restart."""
    fresh = StartPoint(StartKind.FRESH, schema.initial_phase)
    if restart_from is not None:
        order = [p.id for p in schema.phases]
        if restart_from not in order:
            raise RestartError(
                f"Phase {restart_from!r} not in lifecycle. Valid phases: {', '.join(order)}"
            )
        found = _matching(candidates, fingerprint, goal) if fingerprint else None
        if found is None:
            raise RestartError(
                f"No checkpoint found for this subject. "
                f"Cannot restart from {restart_from!r} without a prior run."
            )
        return _split_at_phase(found, order, restart_from)
    if not resume or fingerprint is None:
        return fresh
    found = _matching(candidates, fingerprint, goal)
    if found is None:
        return fresh
    if found.next_phase is None or found.latest is None:
        reason = (
            "already reached a terminal state"
            if found.next_phase is None
            else "has no checkpoint after its last visit"
        )
        return StartPoint(
            StartKind.FRESH,
            schema.initial_phase,
            source_run=found.run_id,
            note=f"The checkpointed run {found.run_id} {reason}. Starting fresh.",
        )
    return StartPoint(
        StartKind.RESUME,
        found.next_phase,
        committed=found.committed,
        attempts=found.attempts,
        restore=found.latest,
        source_run=found.run_id,
        note=(
            f"Resuming run {found.run_id}: restored "
            f"{[b.phase for b in found.committed]}, continuing from {found.next_phase}."
        ),
    )


def _split_at_phase(found: CheckpointIndex, order: list[str], restart_from: str) -> StartPoint:
    restart_idx = order.index(restart_from)
    kept: list[Boundary] = []
    demoted: list[VisitRecord] = []
    for boundary in found.committed:
        if boundary.phase in order and order.index(boundary.phase) < restart_idx:
            kept.append(boundary)
        else:
            demoted.append(boundary.record)
    restore = kept[-1].checkpoint if kept else None
    if kept and restore is None:
        # The kept phases' work is in the ledger only; without it they never ran.
        raise RestartError(
            f"The boundary before {restart_from!r} ({kept[-1].phase}) has no checkpoint. "
            f"Cannot restart from {restart_from!r}."
        )
    return StartPoint(
        StartKind.RESTART,
        restart_from,
        committed=tuple(kept),
        attempts=found.attempts + tuple(demoted),
        restore=restore,
        source_run=found.run_id,
        note=(
            f"Restarting from {restart_from}: keeping {[b.phase for b in kept]}, "
            f"{len(found.attempts) + len(demoted)} prior attempt(s) loaded."
        ),
    )


def plan_prune(
    current: CheckpointIndex,
    own_entries: Sequence[str],
    others: Sequence[CheckpointIndex],
    finished: frozenset[str],
    *,
    across_runs: bool,
) -> PrunePlan:
    """The checkpoints to delete for ``current``, and the indexes to rewrite first.

    ``own_entries`` are the names in the current run's checkpoint tree;
    ``others`` are the other runs' indexes; ``finished`` holds the ids of
    runs that have ended (their summary is written). ``across_runs`` is set
    once, when the run has ended and ``current`` is its final index.
    """
    keep = set(current.references())
    for other in others:
        if other.run_id not in finished:
            keep |= other.references()
    own = current.run_id
    deletes: list[EntryKey] = [
        (own, n)
        for n in sorted(own_entries)
        if (own, n) not in keep and re.fullmatch(CHECKPOINT_NAME_PATTERN, n)
    ]
    if not across_runs:
        return PrunePlan(rewrites=(), deletes=tuple(deletes))
    phases = {
        b.phase
        for b in current.committed
        if b.checkpoint is not None and b.checkpoint.run_id == own
    }
    doomed: set[EntryKey] = set()
    for other in others:
        if (
            other.run_id == own
            or other.run_id not in finished
            or other.fingerprint != current.fingerprint
            or other.goal != current.goal
        ):
            continue
        for boundary in other.committed:
            ref = boundary.checkpoint
            if ref is None or boundary.phase not in phases or ref.run_id != other.run_id:
                continue
            key = (ref.run_id, ref.name)
            if key not in keep:
                doomed.add(key)
    frozen = frozenset(doomed)
    rewrites = tuple(o.without(frozen) for o in others if o.references() & frozen)
    return PrunePlan(rewrites=rewrites, deletes=(*deletes, *sorted(frozen)))
