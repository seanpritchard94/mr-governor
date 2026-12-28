"""The ``EnginePolicy`` interface: a domain's hooks inside the engine (architecture 7.8).

Based on ``ClientPolicy`` in GOVERNOR's ``designs/domain-split.md``
(``preflight_check``, ``evaluate_phase``, ``should_halt``, ``finalize``). It
runs in the engine, which is trusted, and calls tools only through the
engine-side facade (:class:`~governor_core.engine_tools.EngineTools`) under
the domain's engine role. That role is built from the tools the policy
declares (:attr:`EnginePolicy.declared_tools`), which whoever wires the
lifecycle passes to ``EngineGrants(declared=...)``.

Hook order for one run::

    preflight
    for each phase visit:
        on_phase_start       -> sections to add to the visit's prompt
        (the visit runs; the engine cancels the run's unfinished jobs)
        on_phase_end         -> trigger and directive overrides
        (the engine closes the phase span, then resolves the transition)
        should_halt          -> stop the run early?
    finalize                 -> the domain's outcome

**``on_phase_end`` runs before the engine closes the phase span**, so its
overrides land on the span (``governor.phase.transition_overridden``), as
GOVERNOR's ``PhaseFinalizer`` arranges. It runs only after the engine-only
job-cancellation tool has returned. It sees every visit's exit, whichever gate
or budget ended it. The phase's quality score comes from the domain's
``ProgressSignal``, not from this hook.

Every async hook runs through
:func:`~governor_core.engine_tools.run_policy_hook`, so a denied tool call
fails the run even if the hook catches the error.

This interface is frozen for 0.6, Phase 1 and Phase 7 (review queue, 0.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import AwareDatetime, Field, NonNegativeInt, model_validator

from governor_core.engine_tools import EngineTools
from governor_core.events import ToolCalled
from governor_core.memory import MemoryScope
from governor_core.policy.names import QualifiedTool
from governor_core.ports.runtime import PhaseOutcome
from governor_core.types.base import FrozenModel
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Section

__all__ = [
    "EnginePolicy",
    "FinalizeContext",
    "Halt",
    "HaltContext",
    "HaltReason",
    "NullEnginePolicy",
    "PhaseEnd",
    "PhaseEndContext",
    "PhaseEndResult",
    "PhaseStartContext",
    "PhaseStartResult",
    "PolicyOverrideError",
    "PreflightContext",
    "PreflightResult",
    "Proceed",
    "VisitRecord",
    "resolve_phase_end",
]


class VisitRecord(FrozenModel):
    """One finished phase visit, as the engine recorded it.

    ``trigger`` is the final trigger, after any override. ``score`` is the
    domain's ``ProgressSignal`` for the visit, if it has one.
    """

    phase: str
    visit: NonNegativeInt
    outcome: PhaseOutcome
    trigger: str
    directive: BacktrackDirective | None = None
    transition_overridden: bool = False
    score: float | None = None
    started_at: AwareDatetime
    ended_at: AwareDatetime


# ----- Results ------------------------------------------------------------------


class Proceed(FrozenModel):
    """Go on with the run.

    ``goal`` is the run's goal (it picks goal-dependent roles) and
    ``fingerprint`` the content fingerprint of its subject, which selects a
    checkpoint on resume (plan 1.4). Both come from the domain's inspection
    tools; a domain with neither leaves them ``None``, and then the run
    neither resumes nor restarts.

    ``memory_scope`` is the run's memory scope, which the domain's memory
    policy derives from the same inspection (plan 4.2). The engine puts it
    in the tokens' ``mem_scope`` claim as ``<domain>:<key>``; with none, the
    run's tokens carry no memory scope, so it neither recalls nor writes
    memories.
    """

    kind: Literal["proceed"] = "proceed"
    goal: str | None = None
    fingerprint: str | None = Field(default=None, min_length=1)
    memory_scope: MemoryScope | None = None


class Halt(FrozenModel):
    """Stop the run before any paid call. ``reason`` is a short machine-readable code."""

    kind: Literal["halt"] = "halt"
    reason: str = Field(min_length=1)
    detail: JsonObject = Field(default_factory=dict)


type PreflightResult = Proceed | Halt


class PhaseStartResult(FrozenModel):
    """Sections to add to the visit's prompt.

    Text the policy writes from trusted inputs is :attr:`Source.INSTRUCTION`
    (the engine registers it with the guard service); text it quotes from a
    tool result keeps that source.
    """

    sections: tuple[Section, ...] = ()


class PhaseEndResult(FrozenModel):
    """Overrides for the visit's exit. ``None`` keeps the visit's own value.

    A directive override replaces the visit's directive: to add to it, return
    a merged copy; ``clear_directive`` drops it. ``reason`` explains the override on the phase span.
    """

    trigger: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    directive: BacktrackDirective | None = None
    clear_directive: bool = False
    """Drop the visit's directive (for example when overriding to the forward trigger)."""
    reason: str = ""

    @model_validator(mode="after")
    def _one_directive_change(self) -> Self:
        if self.clear_directive and self.directive is not None:
            raise ValueError("an override either replaces the directive or clears it, not both")
        return self


class HaltReason(FrozenModel):
    reason: str = Field(min_length=1)
    detail: JsonObject = Field(default_factory=dict)


# ----- Contexts -----------------------------------------------------------------
# Plain dataclasses: they carry the live tool facade, so they are not data.


@dataclass(frozen=True, slots=True)
class PreflightContext:
    run_id: str
    tools: EngineTools
    parameters: JsonObject = field(default_factory=dict)
    """The domain's run parameters from the submit request; the policy validates them."""


@dataclass(frozen=True, slots=True)
class PhaseStartContext:
    run_id: str
    phase: str
    visit: int
    directive: BacktrackDirective | None
    """The directive the visit must honour, if it re-enters after a backtrack."""
    history: tuple[VisitRecord, ...]
    tools: EngineTools


@dataclass(frozen=True, slots=True)
class PhaseEndContext:
    run_id: str
    phase: str
    visit: int
    outcome: PhaseOutcome
    trigger: str
    """The visit's trigger before overrides: the outcome's, or the
    budget-exhausted trigger the engine chose."""
    triggers: tuple[str, ...]
    """The phase's declared triggers; an override must be one of them."""
    tool_events: tuple[ToolCalled, ...]
    """The visit's tool-call events, from the worker (untrusted; fine for steering)."""
    history: tuple[VisitRecord, ...]
    tools: EngineTools


@dataclass(frozen=True, slots=True)
class HaltContext:
    run_id: str
    history: tuple[VisitRecord, ...]
    last_trigger: str


@dataclass(frozen=True, slots=True)
class FinalizeContext:
    run_id: str
    history: tuple[VisitRecord, ...]
    tools: EngineTools
    termination_reason: str = ""
    """Why the run ended (``terminal_success``, ``loop_guard``, ...), so a
    policy can act on a halt, such as a last blend before a backtrack-cap halt."""
    tool_events: tuple[ToolCalled, ...] = ()
    """Every tool event of every visit this run made, in order, pruned visits
    included, so a domain can aggregate across visits (GOVERNOR's best-seen
    metrics walked committed and pruned phases alike). Visits a resumed run
    inherited carry no events: their events were not kept."""


# ----- The interface --------------------------------------------------------------


@runtime_checkable
class EnginePolicy(Protocol):
    @property
    def declared_tools(self) -> frozenset[QualifiedTool]:
        """Every tool any hook calls. The engine role is built from these."""
        ...

    async def preflight(self, context: PreflightContext) -> PreflightResult:
        """Before any paid call: inspect, validate, then halt or seed the run's configuration."""
        ...

    async def on_phase_start(self, context: PhaseStartContext) -> PhaseStartResult: ...

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        """Runs before the engine closes the phase span (see the module docstring)."""
        ...

    def should_halt(self, context: HaltContext) -> HaltReason | None:
        """Stop the run early (a plateau, say). Pure: no tool calls."""
        ...

    async def finalize(self, context: FinalizeContext) -> JsonObject:
        """The run's ``domain_outcome``."""
        ...


class NullEnginePolicy:
    """Declares nothing, proceeds, overrides nothing, never halts, returns an empty outcome."""

    @property
    def declared_tools(self) -> frozenset[QualifiedTool]:
        return frozenset()

    async def preflight(self, context: PreflightContext) -> PreflightResult:
        return Proceed()

    async def on_phase_start(self, context: PhaseStartContext) -> PhaseStartResult:
        return PhaseStartResult()

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        return PhaseEndResult()

    def should_halt(self, context: HaltContext) -> HaltReason | None:
        return None

    async def finalize(self, context: FinalizeContext) -> JsonObject:
        return {}


# ----- Applying overrides -----------------------------------------------------


class PolicyOverrideError(Exception):
    """An ``on_phase_end`` override named a trigger the phase does not declare."""


@dataclass(frozen=True, slots=True)
class PhaseEnd:
    """The visit's exit after overrides. ``overridden`` goes on the phase span."""

    trigger: str
    directive: BacktrackDirective | None
    overridden: bool
    reason: str = ""


def resolve_phase_end(context: PhaseEndContext, result: PhaseEndResult) -> PhaseEnd:
    """Apply ``result``'s overrides to the visit's own exit."""
    trigger = result.trigger if result.trigger is not None else context.trigger
    if trigger not in context.triggers:
        raise PolicyOverrideError(
            f"on_phase_end chose trigger {trigger!r}, which phase {context.phase!r} "
            f"does not declare ({', '.join(context.triggers)})"
        )
    own_directive = context.outcome.directive
    if result.clear_directive:
        directive = None
    elif result.directive is not None:
        directive = result.directive
    else:
        directive = own_directive
    overridden = trigger != context.trigger or directive != own_directive
    return PhaseEnd(trigger, directive, overridden, result.reason if overridden else "")
