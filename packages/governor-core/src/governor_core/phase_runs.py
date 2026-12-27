"""The agent-worker's phase-run API, as data both sides share (architecture 7.7, plan 1.5).

The engine starts a visit with ``POST /phase-runs`` (body: the
:class:`~governor_core.ports.runtime.PhaseSpec`, from ``PhaseSpec.to_wire``)
and gets a :class:`PhaseRunAccepted`. It reads the visit's events as
server-sent events from ``GET /phase-runs/{id}/events``: each SSE ``event``
is the payload's ``kind`` and its ``data`` the payload's JSON, parsed with
:data:`PHASE_RUN_EVENT`. The stream ends after exactly one terminal event
(:class:`PhaseRunEnded`, :class:`PhaseRunFailed` or
:class:`PhaseRunCancelled`). ``DELETE /phase-runs/{id}`` cancels the visit.

Everything here comes from the untrusted worker (principle 6): the events
steer workflow quality, and the gateway's call record is the audit.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from governor_core.events import ToolCalled
from governor_core.ports.runtime import PhaseOutcome
from governor_core.types.base import FrozenModel

__all__ = [
    "PHASE_RUN_EVENT",
    "PhaseRunAccepted",
    "PhaseRunCancelled",
    "PhaseRunEnded",
    "PhaseRunEvent",
    "PhaseRunFailed",
    "PhaseRunState",
    "PhaseRunStatus",
]


class PhaseRunState(StrEnum):
    RUNNING = "running"
    ENDED = "ended"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PhaseRunAccepted(FrozenModel):
    """The reply to ``POST /phase-runs``."""

    id: str = Field(min_length=1)
    events: str = Field(min_length=1)
    """The path of the visit's event stream."""


class PhaseRunEnded(FrozenModel):
    """The visit ended with an outcome: a trigger or a spent budget."""

    kind: Literal["phase_run_ended"] = "phase_run_ended"
    outcome: PhaseOutcome


class PhaseRunFailed(FrozenModel):
    """The visit stopped on an error (a failed model call, a broken session)."""

    kind: Literal["phase_run_failed"] = "phase_run_failed"
    error: str


class PhaseRunCancelled(FrozenModel):
    """The engine cancelled the visit (``DELETE /phase-runs/{id}``)."""

    kind: Literal["phase_run_cancelled"] = "phase_run_cancelled"


type PhaseRunEvent = Annotated[
    ToolCalled | PhaseRunEnded | PhaseRunFailed | PhaseRunCancelled, Field(discriminator="kind")
]

PHASE_RUN_EVENT: TypeAdapter[PhaseRunEvent] = TypeAdapter(PhaseRunEvent)
"""Parses one event's ``data``."""


class PhaseRunStatus(FrozenModel):
    """The reply to ``GET /phase-runs/{id}``."""

    id: str = Field(min_length=1)
    state: PhaseRunState
    outcome: PhaseOutcome | None = None
    error: str | None = None
