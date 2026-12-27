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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import AwareDatetime, Field, NonNegativeInt

from governor_core.engine_policy import VisitRecord
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.ports.run_store import ENTRY_NAME_PATTERN
from governor_core.types.base import FrozenModel
from governor_core.types.ids import RunId

__all__ = [
    "CHECKPOINT_INDEX_ENTRY",
    "Boundary",
    "CheckpointIndex",
    "CheckpointRef",
    "RestartError",
    "StartKind",
    "StartPoint",
    "plan_start",
]

CHECKPOINT_INDEX_ENTRY = "checkpoints.json"
"""The index's entry name in the run's records tree."""


class CheckpointRef(FrozenModel):
    """A checkpoint ds-tools wrote: the run whose tree holds it, its name and hash."""

    run_id: RunId
    name: str = Field(pattern=ENTRY_NAME_PATTERN, max_length=512)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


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
