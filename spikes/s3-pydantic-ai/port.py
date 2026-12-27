"""A throwaway sketch of the runtime port from architecture section 7.7, for spike S3.

These are not the frozen 0.4 types. They hold just enough of `PhaseSpec`, `PhaseHooks`
and `PhaseOutcome` to test that every field and hook point maps onto Pydantic AI.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

# --- Gate decisions -------------------------------------------------------------------


@dataclass(frozen=True)
class Continue:
    """Let the loop carry on."""


@dataclass(frozen=True)
class Inject:
    """Add a message for the model (GOVERNOR's reflection, scorecard and re-prompt text)."""

    message: str


@dataclass(frozen=True)
class Exit:
    """End the visit now with this trigger, as GOVERNOR's forced exits do."""

    trigger: str
    directive: dict[str, Any] | None = None
    reasoning: str = ""


GateDecision = Continue | Inject | Exit


# --- What a gate sees -----------------------------------------------------------------


@dataclass(frozen=True)
class ModelTurn:
    """The view a gate gets around one model call."""

    turn: int
    tool_calls: Sequence[str] = ()
    text: str = ""


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ToolOutcome:
    """A tool result as gates read it: structured content when the server sent it."""

    structured: dict[str, Any] | None
    text: str | None
    is_error: bool = False


class PhaseGate(Protocol):
    async def before_model(self, turn: ModelTurn) -> GateDecision: ...

    async def after_model(self, turn: ModelTurn) -> GateDecision: ...

    async def before_tool(self, call: ToolCall) -> GateDecision: ...

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision: ...


class BaseGate:
    """A gate that always continues; subclasses override the points they care about."""

    async def before_model(self, turn: ModelTurn) -> GateDecision:
        return Continue()

    async def after_model(self, turn: ModelTurn) -> GateDecision:
        return Continue()

    async def before_tool(self, call: ToolCall) -> GateDecision:
        return Continue()

    async def after_tool(self, call: ToolCall, outcome: ToolOutcome) -> GateDecision:
        return Continue()


# --- PhaseSpec and PhaseOutcome ---------------------------------------------------------


@dataclass(frozen=True)
class PromptSection:
    """One system prompt section. `registered` sections are the ones the engine registers for G1."""

    text: str
    source: Literal["instruction", "readme", "memory", "tool_result", "gate"] = "instruction"
    registered: bool = True


@dataclass(frozen=True)
class Budgets:
    max_turns: int | None = None
    max_tool_calls: int | None = None
    max_cost_usd: float | None = None
    deadline_s: float | None = None
    """Seconds from the start of the visit (the engine sends an absolute deadline; the adapter converts)."""


@dataclass(frozen=True)
class PhaseSpec:
    system_sections: Sequence[PromptSection]
    user_prompt: str
    mcp_url: str
    phase_token: str
    llm_base_url: str
    model_tier: str
    budgets: Budgets
    finish_tool_schema: dict[str, Any]
    finish_tool_name: str = "signal_transition"
    span_context: dict[str, str] = field(default_factory=dict)
    """A W3C carrier (`traceparent`, `tracestate`) for the engine's phase span (`Monitor.inject`)."""


ExitReason = Literal["signal", "gate", "budget", "deadline", "cancelled", "model_error"]


@dataclass
class CallUsage:
    model: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float | None


@dataclass
class ToolEvent:
    name: str
    args: dict[str, Any]
    refusal: str | None
    is_error: bool
    denied: bool = False


@dataclass
class PhaseOutcome:
    exit_reason: ExitReason
    trigger: str | None
    directive: dict[str, Any] | None
    reasoning: str
    calls: list[CallUsage] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    budget_exhausted: str | None = None
