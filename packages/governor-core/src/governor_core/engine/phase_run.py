"""The phase-run API between the engine and the agent-worker (architecture 7.7).

The engine's dispatcher is the client and the worker (plan 1.5) the
server. Both sides use these types, so the wire format lives in the core:

- ``POST /phase-runs`` with the :class:`~governor_core.ports.runtime.PhaseSpec`
  (``PhaseSpec.to_wire()``, token included) answers ``201`` with a
  :class:`PhaseRunCreated`. The worker starts the visit at once.
- ``GET /phase-runs/{id}/events`` is a server-sent event stream. Each event's
  ``event`` field is a :class:`PhaseRunEvent` value and its ``data`` a JSON
  body: a :class:`~governor_core.events.ToolCalled` per finished tool call,
  then exactly one ``outcome`` (a
  :class:`~governor_core.ports.runtime.PhaseOutcome`) or ``failed`` (a
  :class:`PhaseRunFailed`), after which the stream ends. A client that
  connects late gets every event from the start.
- ``DELETE /phase-runs/{id}`` cancels the visit and answers (``200`` or
  ``204``) only once the runtime has stopped, so the engine can close the
  visit on the tool servers next. Cancelling a finished or unknown run is
  not an error (``204``/``404`` both mean "not running").

The paths are relative to the worker's base URL.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from governor_core.types.base import FrozenModel

__all__ = [
    "PHASE_RUNS_PATH",
    "PhaseRunCreated",
    "PhaseRunEvent",
    "PhaseRunFailed",
]

PHASE_RUNS_PATH = "/phase-runs"


class PhaseRunEvent(StrEnum):
    TOOL_CALLED = "tool_called"
    OUTCOME = "outcome"
    FAILED = "failed"


class PhaseRunCreated(FrozenModel):
    id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,128}$")


class PhaseRunFailed(FrozenModel):
    """The runtime could not finish the visit (a model or tool session error)."""

    message: str
