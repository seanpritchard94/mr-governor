"""Phase hooks: the gates a runtime calls around each model and tool call (architecture 7.7).

A :class:`PhaseHooks` is an ordered chain of :class:`PhaseGate`. The runtime
calls it at four points, and each returns a :data:`GateDecision`:

- :class:`Continue`: carry on.
- :class:`Inject`: add these sections as a user message before the next
  model call. The current step still happens: an ``Inject`` from
  ``before_tool`` does not skip the call.
- :class:`Exit`: end the visit with this trigger (and directive) now. From
  ``before_model`` or ``before_tool``, the call is not made.

The chain runs gates in order. The first ``Exit`` wins and the rest are not
asked; otherwise every gate's injected sections are joined, in gate order.

Gates steer workflow quality. They are not a security control, and they run
in the untrusted worker (principle 1). They read structured tool results,
never message text (7.8). They are synchronous and pure: a gate needing I/O
belongs in the engine's ``EnginePolicy`` instead.

Runtimes differ in what they can honour (7.7, "Feasibility"). A runtime
declares its :class:`RuntimeCapability` set and each gate the set it needs;
:func:`check_runtime_supports` refuses a mismatch at startup.

This interface is frozen for 0.6, Phase 1 and Phase 7 (review queue, 0.4).
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import ClassVar, Literal, Protocol, runtime_checkable

from pydantic import Field, NonNegativeInt, field_validator

from governor_core.errors import ConfigurationError
from governor_core.ports.model import ModelResponse
from governor_core.types.base import FrozenModel
from governor_core.types.directives import BacktrackDirective
from governor_core.types.messages import Message, Section, Source
from governor_core.types.tools import ToolCall, ToolResult

__all__ = [
    "CONTINUE",
    "AfterModel",
    "AfterTool",
    "BaseGate",
    "BeforeModel",
    "BeforeTool",
    "Continue",
    "Exit",
    "GateContext",
    "GateDecision",
    "HookPoint",
    "Inject",
    "PhaseGate",
    "PhaseHooks",
    "RuntimeCapability",
    "UnsupportedHooksError",
    "check_runtime_supports",
]


# ----- Decisions ----------------------------------------------------------------


class Continue(FrozenModel):
    kind: Literal["continue"] = "continue"


CONTINUE = Continue()


class Inject(FrozenModel):
    """Sections to add before the next model call.

    A gate writes its own words with :attr:`Source.GATE` and quotes any tool
    output or model text in a separate section with that content's source,
    so prompt assembly frames it as data. A gate cannot write
    :attr:`Source.INSTRUCTION`: only the engine writes instructions.
    """

    kind: Literal["inject"] = "inject"
    sections: tuple[Section, ...] = Field(min_length=1)

    @field_validator("sections")
    @classmethod
    def _no_instructions(cls, sections: tuple[Section, ...]) -> tuple[Section, ...]:
        if any(s.source is Source.INSTRUCTION for s in sections):
            raise ValueError("a gate cannot inject instruction sections")
        return sections


class Exit(FrozenModel):
    """End the visit now with ``trigger``. ``reason`` explains it on the phase span."""

    kind: Literal["exit"] = "exit"
    trigger: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    directive: BacktrackDirective | None = None
    reason: str = ""


type GateDecision = Continue | Inject | Exit


# ----- What a gate sees -----------------------------------------------------------


class GateContext(FrozenModel):
    """Where the visit is. ``tool_calls`` counts model-issued calls so far."""

    run_id: str
    phase: str
    visit: NonNegativeInt
    turn: NonNegativeInt
    tool_calls: NonNegativeInt
    triggers: tuple[str, ...]
    """The phase's declared transition triggers."""
    finish_rejections: NonNegativeInt = 0
    """Finish calls the runtime has rejected in a row: for arguments that do
    not parse, an undeclared trigger, or a success before the directive's
    required tools. A tool call that succeeds resets it (decision record 0027)."""


class BeforeModel(FrozenModel):
    context: GateContext
    messages: tuple[Message, ...]


class AfterModel(FrozenModel):
    context: GateContext
    response: ModelResponse


class BeforeTool(FrozenModel):
    context: GateContext
    call: ToolCall


class AfterTool(FrozenModel):
    context: GateContext
    call: ToolCall
    result: ToolResult


# ----- Capabilities --------------------------------------------------------------


class HookPoint(StrEnum):
    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"


class RuntimeCapability(StrEnum):
    """What a runtime can honour. The first four are the hook points."""

    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    INJECT = "inject"
    """Add a message mid-loop."""
    FORCED_EXIT = "forced_exit"
    """End the visit from a hook."""
    PER_CALL_USAGE = "per_call_usage"
    PROMPT_CACHE = "prompt_cache"


# ----- Gates and the chain -------------------------------------------------------


@runtime_checkable
class PhaseGate(Protocol):
    """One gate. Subclass :class:`BaseGate` to implement only some points."""

    @property
    def name(self) -> str: ...

    @property
    def requires(self) -> frozenset[RuntimeCapability]: ...

    def before_model(self, event: BeforeModel) -> GateDecision: ...

    def after_model(self, event: AfterModel) -> GateDecision: ...

    def before_tool(self, event: BeforeTool) -> GateDecision: ...

    def after_tool(self, event: AfterTool) -> GateDecision: ...


class BaseGate:
    """A gate that continues at every point. Override the points you need.

    ``requires`` is the hook points a subclass overrides plus ``emits``, the
    decisions it may return beyond ``Continue``. ``emits`` defaults to both
    ``INJECT`` and ``FORCED_EXIT``; narrow it in a gate that never exits or
    never injects, so it can run on more runtimes.
    """

    emits: ClassVar[frozenset[RuntimeCapability]] = frozenset(
        {RuntimeCapability.INJECT, RuntimeCapability.FORCED_EXIT}
    )

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def requires(self) -> frozenset[RuntimeCapability]:
        overridden = {
            RuntimeCapability(point.value)
            for point in HookPoint
            if getattr(type(self), point.value) is not getattr(BaseGate, point.value)
        }
        return frozenset(overridden) | type(self).emits

    def before_model(self, event: BeforeModel) -> GateDecision:
        return CONTINUE

    def after_model(self, event: AfterModel) -> GateDecision:
        return CONTINUE

    def before_tool(self, event: BeforeTool) -> GateDecision:
        return CONTINUE

    def after_tool(self, event: AfterTool) -> GateDecision:
        return CONTINUE


def _combine(decisions: Iterable[GateDecision]) -> GateDecision:
    sections: list[Section] = []
    for decision in decisions:
        if isinstance(decision, Exit):
            return decision
        if isinstance(decision, Inject):
            sections.extend(decision.sections)
    return Inject(sections=tuple(sections)) if sections else CONTINUE


class PhaseHooks:
    """The gates of one phase visit, in order: the core's generic gates, then the domain's."""

    def __init__(self, gates: Iterable[PhaseGate] = ()) -> None:
        self._gates = tuple(gates)

    @property
    def gates(self) -> tuple[PhaseGate, ...]:
        return self._gates

    @property
    def requires(self) -> frozenset[RuntimeCapability]:
        needed: frozenset[RuntimeCapability] = frozenset()
        for gate in self._gates:
            needed |= gate.requires
        return needed

    # Generators keep the chain lazy, so gates after an Exit are not asked.
    def before_model(self, event: BeforeModel) -> GateDecision:
        return _combine(g.before_model(event) for g in self._gates)

    def after_model(self, event: AfterModel) -> GateDecision:
        return _combine(g.after_model(event) for g in self._gates)

    def before_tool(self, event: BeforeTool) -> GateDecision:
        return _combine(g.before_tool(event) for g in self._gates)

    def after_tool(self, event: AfterTool) -> GateDecision:
        return _combine(g.after_tool(event) for g in self._gates)


class UnsupportedHooksError(ConfigurationError):
    """A runtime cannot honour a gate the domain needs. Raised at startup."""

    def __init__(self, missing: dict[str, frozenset[RuntimeCapability]]) -> None:
        self.missing = missing
        listed = "; ".join(
            f"{gate} needs {', '.join(sorted(c.value for c in caps))}"
            for gate, caps in sorted(missing.items())
        )
        super().__init__(f"The agent runtime cannot honour these gates: {listed}.")


def check_runtime_supports(capabilities: frozenset[RuntimeCapability], hooks: PhaseHooks) -> None:
    """Raise :class:`UnsupportedHooksError` if any gate needs a capability the runtime lacks."""
    missing = {
        gate.name: gate.requires - capabilities
        for gate in hooks.gates
        if gate.requires - capabilities
    }
    if missing:
        raise UnsupportedHooksError(missing)
