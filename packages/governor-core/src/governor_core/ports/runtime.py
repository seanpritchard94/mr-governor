"""The ``AgentRuntime`` port: run one phase visit to a transition (architecture 7.7).

``AgentRuntime.run_phase(spec, hooks) -> PhaseOutcome``. The engine builds
the :class:`PhaseSpec`, plain data that crosses the HTTPS phase-run API to
the worker; the worker builds the :class:`~governor_core.hooks.PhaseHooks`
from the core's and the domain's gates and runs the visit.

**Budgets.** A runtime enforces ``spec.budgets`` and ``spec.deadline`` with
the budget breaker, so it can stop cleanly. When one runs out it reports
*which* (``exhausted``) and no trigger: the engine picks the budget-exhausted
trigger from the lifecycle's order of preference. The binding limits are the
engine's deadline and the gateway-metered budget; the worker's copy only lets
it stop first.

This interface is frozen for 0.6, Phase 1 and Phase 7 (review queue, 0.4),
pending the recheck against spike S3.
"""

from __future__ import annotations

from typing import Protocol, Self, runtime_checkable

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeInt,
    SecretStr,
    SerializationInfo,
    field_serializer,
    model_validator,
)

from governor_core.budget import BudgetDimension
from governor_core.fail_mode import FailMode
from governor_core.hooks import PhaseHooks, RuntimeCapability
from governor_core.lifecycle.schema import Budgets
from governor_core.ports.tools import ToolNameError, qualified_name
from governor_core.registry import Port
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_core.types.ids import RunId
from governor_core.types.messages import Message, Section
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec

__all__ = [
    "AGENT_RUNTIME_PORT",
    "AgentRuntime",
    "PhaseOutcome",
    "PhaseSpec",
    "PhaseStats",
    "REVEAL_SECRETS",
    "StubAgentRuntime",
    "refuse_before_gateway",
]


REVEAL_SECRETS = "reveal_secrets"
"""Serialization context key that makes :class:`PhaseSpec` write its token in JSON."""


class PhaseSpec(BaseModel):
    """Everything a worker needs for one phase visit.

    ``model`` is the model id the run's configuration binds ``model_tier`` to.
    ``deadline`` is absolute, computed by the engine when it opened the visit;
    ``budgets.deadline_seconds`` is only where it came from. ``directive`` is
    the backtrack directive the re-entered phase must honour, if any.
    ``span_context`` is the engine phase span's context
    (:meth:`~governor_core.ports.monitor.Monitor.inject`). ``finish_tool`` is
    the schema of ``signal_transition``.

    ``token`` is the visit's phase token, valid until ``token_expires_at``.
    A worker renews it by posting it, as a bearer token, to ``refresh_url``
    (the engine's refresh endpoint) before then; without a ``refresh_url``
    the token is not renewable.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    phase: str = Field(min_length=1)
    visit: NonNegativeInt
    system: tuple[Section, ...] = Field(min_length=1)
    messages: tuple[Message, ...] = ()
    mcp_url: HttpUrl
    token: SecretStr
    token_expires_at: AwareDatetime | None = None
    refresh_url: HttpUrl | None = None
    model_tier: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    model: str = Field(min_length=1)
    model_catalog_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    """The engine's model catalog (:meth:`ModelCatalog.digest`), which priced
    ``model`` at preflight. A worker whose client prices from another catalog
    refuses the visit before any call (plan 3.3), so the two cannot differ
    unnoticed."""
    budgets: Budgets = Budgets()
    deadline: AwareDatetime | None = None
    triggers: tuple[str, ...] = Field(min_length=1)
    finish_tool: ToolSpec
    directive: BacktrackDirective | None = None
    span_context: dict[str, str] = Field(default_factory=dict)

    @field_serializer("token", when_used="json")
    def _token_for_the_wire(self, token: SecretStr, info: SerializationInfo) -> str:
        # Masked unless the caller opts in, so a spec dumped to a log or a span
        # never carries the token. Use to_wire() for the phase-run request.
        context = info.context
        if isinstance(context, dict) and context.get(REVEAL_SECRETS) is True:
            return token.get_secret_value()
        return str(token)

    def to_wire(self) -> str:
        """The spec as JSON for the phase-run request, token included."""
        return self.model_dump_json(context={REVEAL_SECRETS: True})

    @model_validator(mode="after")
    def _deadline_set(self) -> Self:
        if self.budgets.deadline_seconds is not None and self.deadline is None:
            raise ValueError("budgets set deadline_seconds, so the spec needs a deadline")
        return self


class PhaseStats(BaseModel):
    """Counts for one visit. ``tool_calls`` excludes job-status polls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    turns: NonNegativeInt = 0
    tool_calls: NonNegativeInt = 0
    tool_errors: NonNegativeInt = 0
    invalid_triggers: NonNegativeInt = 0
    """Finish-tool calls rejected for naming a trigger the phase does not declare
    (the phase span's ``governor.phase.invalid_trigger_count``)."""


class PhaseOutcome(BaseModel):
    """How a visit ended: a trigger (from the model's finish tool or a gate's
    ``Exit``), or the budget that ran out. Exactly one of the two."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$")
    exhausted: BudgetDimension | None = None
    directive: BacktrackDirective | None = None
    summary: str = ""
    """Model-written; present it as :attr:`Source.MODEL` if it reaches a prompt."""
    exited_by: str | None = None
    """The gate that forced the exit, if one did."""
    cost: Cost = Cost()
    stats: PhaseStats = PhaseStats()

    @model_validator(mode="after")
    def _one_ending(self) -> Self:
        if (self.trigger is None) == (self.exhausted is None):
            raise ValueError("an outcome has a trigger or an exhausted budget, not both or neither")
        if self.directive is not None and self.trigger is None:
            raise ValueError("only a visit that chose a trigger can carry a directive")
        return self


@runtime_checkable
class AgentRuntime(Protocol):
    @property
    def capabilities(self) -> frozenset[RuntimeCapability]:
        """What this runtime honours (checked with ``check_runtime_supports``)."""
        ...

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome: ...


class StubAgentRuntime:
    """Ends every visit with one fixed outcome, calling no model and no gate."""

    def __init__(
        self,
        outcome: PhaseOutcome,
        *,
        capabilities: frozenset[RuntimeCapability] = frozenset(RuntimeCapability),
    ) -> None:
        self._outcome = outcome
        self._capabilities = capabilities
        self.specs: list[PhaseSpec] = []

    @property
    def capabilities(self) -> frozenset[RuntimeCapability]:
        return self._capabilities

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
        self.specs.append(spec)
        return self._outcome


AGENT_RUNTIME_PORT = Port[AgentRuntime](name="agent_runtime", fail_mode=FailMode.CLOSED)


def refuse_before_gateway(
    call: ToolCall, directive: BacktrackDirective | None
) -> ToolResult | None:
    """The runtime's own refusal of ``call``, or ``None`` when the call goes to the gateway.

    A runtime refuses, without calling the gateway, a name that is not a
    qualified ``target/tool`` and a tool the inbound directive forbids. The
    refusal is an error result like any other, so the gates count it, but it
    spends no tool-call budget, and the visit's ``ToolCalled`` event says it
    never reached the gateway, so the audit does not look for it in the
    gateway's record (plan 2.4). Every runtime, and the engine's in-process
    event tap, decide it here, so they agree.
    """
    try:
        tool = qualified_name(call.name)
    except ToolNameError:
        return ToolResult(
            text=f"Unknown tool {call.name!r}: call one of the tools you were given.",
            is_error=True,
        )
    if directive is not None and tool in directive.forbidden_tools:
        forbidden = ", ".join(sorted(str(t) for t in directive.forbidden_tools))
        return ToolResult(
            text=(
                f"Tool '{tool}' is forbidden by the inbound directive from the prior "
                f"backtrack. Forbidden tools in this phase: {forbidden}. Choose a different "
                "tool, or signal a backtrack with a new directive if the guidance no "
                "longer holds."
            ),
            is_error=True,
        )
    return None
