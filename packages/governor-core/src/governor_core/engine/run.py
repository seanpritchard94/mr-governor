"""Run requests, results and termination reasons."""

from __future__ import annotations

from typing import Final

from pydantic import AwareDatetime, Field, NonNegativeInt

from governor_core.engine.checkpoints import StartKind
from governor_core.engine_policy import VisitRecord
from governor_core.engine_tools import Denial
from governor_core.output_guard import OutputGuardReport
from governor_core.types.base import FrozenModel
from governor_core.types.cost import Cost
from governor_core.types.ids import RunId
from governor_core.types.json import JsonObject

__all__ = [
    "CANCELLED",
    "FAILED",
    "INVALID_TRANSITION",
    "LOOP_GUARD",
    "MAX_ITERATIONS",
    "TERMINAL_SUCCESS",
    "RunRequest",
    "RunResult",
]

TERMINAL_SUCCESS: Final = "terminal_success"
INVALID_TRANSITION: Final = "invalid_transition"
LOOP_GUARD: Final = "loop_guard"
MAX_ITERATIONS: Final = "max_iterations"
"""GOVERNOR's termination reasons. ``global_stagnation`` and ``plateau_ceiling``
are in :mod:`governor_core.engine.progress`; a preflight ``Halt`` or a
``should_halt`` answer ends the run with its own reason (``metric_unsupported``)."""

CANCELLED: Final = "cancelled"
"""New: the run API cancelled the run."""
FAILED: Final = "failed"
"""New: the run could not go on (a missing grant, a worker or launcher
failure, an unpriced model). ``RunResult.error`` says why."""


class RunRequest(FrozenModel):
    """What the run API's submit carries.

    ``launch_options`` go to the domain's tool servers as they start (for
    ds-tools: the dataset location and the job timeout). ``models`` bind
    model tiers to model ids, over the engine's defaults. A submit resumes
    from a matching checkpoint unless ``resume`` is false or it names a
    phase to restart from.
    """

    run_id: RunId
    launch_options: JsonObject = Field(default_factory=dict)
    parameters: JsonObject = Field(default_factory=dict)
    """The domain's run parameters, which its engine policy's ``preflight`` validates
    (for data science: the target column, goal, metric and target score)."""
    models: dict[str, str] = Field(default_factory=dict)
    resume: bool = True
    restart_from: str | None = Field(default=None, min_length=1)


class RunResult(FrozenModel):
    """How a run ended. Generic fields only; the domain's go in ``domain_outcome``."""

    run_id: RunId
    termination_reason: str = Field(min_length=1)
    detail: JsonObject = Field(default_factory=dict)
    error: str | None = None
    start: StartKind = StartKind.FRESH
    start_note: str = ""
    source_run: str | None = None
    goal: str | None = None
    fingerprint: str | None = None
    phases_visited: tuple[str, ...] = ()
    committed: tuple[VisitRecord, ...] = ()
    attempts: tuple[VisitRecord, ...] = ()
    backtracks: NonNegativeInt = 0
    tool_calls: NonNegativeInt = 0
    cost: Cost = Cost()
    domain_outcome: JsonObject = Field(default_factory=dict)
    """As the output guard let it leave the system (G6), when one is configured."""
    outputs: OutputGuardReport | None = None
    """What the output guard (G6) did to the report and artifacts; ``None`` without one."""
    denials: tuple[Denial, ...] = ()
    started_at: AwareDatetime
    finished_at: AwareDatetime
    records_error: str | None = Field(default=None, exclude=True)
    """Why the engine could not write the run's records (its summary or denials), or
    ``None``. Never serialized, so the stored summary does not carry it: the run
    API reports it beside the result, so a lost record is visible, never skipped."""
