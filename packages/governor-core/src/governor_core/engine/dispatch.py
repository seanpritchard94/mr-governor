"""The engine's phase dispatcher: run one visit on an agent runtime.

GOVERNOR's ``orchestration/governor.py`` ran the specialist in process. The
engine now hands a :class:`~governor_core.ports.runtime.PhaseSpec` to a
:class:`PhaseDispatcher`; in the engine service that is the agent-worker's
HTTPS phase-run API (``POST /phase-runs``, server-sent events,
``DELETE /phase-runs/{id}``). Tests and the in-process parity suite use
:class:`InProcessDispatcher`, which runs an ``AgentRuntime`` directly.

**Cancellation is the visit fence's first half.** When the engine cancels
the task awaiting :meth:`PhaseDispatcher.dispatch` (the visit's deadline
passed), the dispatcher must stop the worker's phase run and wait until it
has stopped before it lets the cancellation through. The engine then calls
the tool servers' ``cancel_jobs`` before ``on_phase_end``, the checkpoint
and the next visit (architecture 7.1).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import ClassVar, Protocol, runtime_checkable

from governor_core.budget import utc_now
from governor_core.events import Origin, ToolCalled
from governor_core.hooks import (
    CONTINUE,
    AfterTool,
    BaseGate,
    GateDecision,
    PhaseGate,
    PhaseHooks,
    RuntimeCapability,
)
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec, refuse_before_gateway

__all__ = ["DispatchError", "EventCallback", "InProcessDispatcher", "PhaseDispatcher"]

type EventCallback = Callable[[ToolCalled], None]
"""Receives each of the visit's tool-call events as the worker reports it."""


class DispatchError(Exception):
    """The worker could not run the visit (unreachable, refused the spec, crashed)."""


@runtime_checkable
class PhaseDispatcher(Protocol):
    async def dispatch(self, spec: PhaseSpec, on_event: EventCallback) -> PhaseOutcome:
        """Run one visit to its outcome, reporting tool-call events as they arrive.

        If the awaiting task is cancelled, stop the worker's phase run, wait
        until it has stopped, then let the cancellation propagate.
        """
        ...


class _EventTap(BaseGate):
    """Turns each finished tool call into a ``ToolCalled`` event (worker origin)."""

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset()

    def __init__(self, spec: PhaseSpec, on_event: EventCallback) -> None:
        self._spec = spec
        self._on_event = on_event

    @property
    def name(self) -> str:
        return "event-tap"

    def after_tool(self, event: AfterTool) -> GateDecision:
        self._on_event(
            ToolCalled(
                run_id=self._spec.run_id,
                origin=Origin.WORKER,
                occurred_at=utc_now(),
                phase=self._spec.phase,
                visit=self._spec.visit,
                call_id=event.call.id,
                tool=event.call.name,
                is_error=event.result.is_error,
                structured_content=event.result.structured_content,
                # As the worker reports it, so on_phase_end can match on it.
                refusal_code=event.result.refusal_code,
                reached_gateway=refuse_before_gateway(event.call, self._spec.directive) is None,
                arguments_preview=json.dumps(event.call.arguments, sort_keys=True, default=str),
                result_preview=event.result.text,
            )
        )
        return CONTINUE


class InProcessDispatcher:
    """Runs visits on an in-process ``AgentRuntime``, with the given gates.

    An event tap ahead of the gates reports each tool call, as the worker's
    event stream does, including the call whose result makes a gate exit.
    Cancelling the dispatch cancels the runtime's task.
    """

    def __init__(
        self,
        runtime: AgentRuntime,
        gates: Callable[[PhaseSpec], tuple[PhaseGate, ...]] = lambda spec: (),
    ) -> None:
        self._runtime = runtime
        self._gates = gates

    async def dispatch(self, spec: PhaseSpec, on_event: EventCallback) -> PhaseOutcome:
        # The tap goes first: the chain stops at the first Exit, and the call
        # that tripped a gate must still be reported, as the worker reports it.
        hooks = PhaseHooks((_EventTap(spec, on_event), *self._gates(spec)))
        return await self._runtime.run_phase(spec, hooks)
