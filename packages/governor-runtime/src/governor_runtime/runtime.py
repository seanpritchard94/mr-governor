"""The reference ``AgentRuntime``: GOVERNOR's Specialist loop without its domain logic (architecture 7.7).

One visit is a tool-use loop: ask the model, run the tools it called
through the gateway's ``ToolSession``, give it the results, until it calls
the finish tool, a gate exits, or a budget runs out. Everything a domain
decides (prompts, scorecards, past-peak redirects, the resample rule) lives
in the domain pack's gates and engine policy; everything that enforces
(tool access, the binding budget) lives in the gateway and the engine. The
loop itself:

- **Prompt.** Every ``PhaseSpec.system`` section goes to the model as the
  system prompt, in order and unchanged (review queue, open finding 3):
  the runtime moves none of them into a user turn. ``spec.messages`` open
  the conversation; with none, the runtime adds :data:`KICKOFF`.
- **Tools.** The session's listing, plus the finish tool from
  ``spec.finish_tool``. The runtime serves the finish tool itself. It
  rejects a finish call whose trigger the phase does not declare, whose
  arguments do not parse, or (for the success trigger) that comes before
  every tool ``spec.directive`` requires has been called; the model sees
  the rejection as an error result and may try again.
  It counts the rejections in a row (a successful tool call resets the
  count) in ``GateContext.finish_rejections``, for ``RejectedFinishGate``.
- **Directive.** A call to a tool the directive forbids is refused with an
  error result, without reaching the gateway. This steers only: from
  Phase 2 the phase token's ``deny`` claim is what enforces it.
- **Gates.** ``hooks`` are asked at each point, in order (first ``Exit``
  wins, injected sections are joined). The finish tool gets ``before_tool``
  and never ``after_tool``. A silent turn (text, no tool call) is answered
  with :data:`REPROMPT`, so the conversation stays valid; the silence gate
  decides when to stop.
- **Budgets.** A :class:`~governor_core.budget.BudgetLedger` over
  ``spec.budgets`` and ``spec.deadline``. Every model call goes through the
  core's :class:`~governor_core.decorators.BudgetBreaker` on that ledger,
  which counts the turn, charges the response's metered cost, and (under a
  cost limit) lets one model call run at a time, so the visit overshoots its
  cost budget by at most one call. Tool calls are model-issued calls to the
  gateway, job-status calls excluded. When a budget is spent the visit ends
  with ``PhaseOutcome.exhausted`` and no trigger: the engine picks the
  trigger. The deadline also bounds every model and tool call with a timeout.
- **Events.** Each finished gateway call publishes a
  :class:`~governor_core.events.ToolCalled` on the bus, with the result's
  structured content and refusal code, for ``EnginePolicy.on_phase_end``.
- **Failures.** A tool's error, a gateway denial and a session failure on
  one call all become error results the model can recover from. A model
  call that fails raises out of ``run_phase``: the visit cannot continue
  without its model. That is :class:`~governor_core.ports.model.ModelError`
  from the adapter, or the error of a decorator the worker wraps the model
  in (``PortTimeoutError``, ``CircuitOpenError``). The runtime adds no retry:
  retries and failover belong to the gateway.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import ValidationError

from governor_core.budget import (
    BudgetDimension,
    BudgetExhaustedError,
    BudgetLedger,
    Spend,
    utc_now,
)
from governor_core.decorators import MODEL_METER, BudgetBreaker, decorate
from governor_core.events import EventBus, Origin, ToolCalled
from governor_core.hooks import (
    CONTINUE,
    AfterModel,
    AfterTool,
    BeforeModel,
    BeforeTool,
    Exit,
    GateContext,
    GateDecision,
    Inject,
    PhaseGate,
    PhaseHooks,
    RuntimeCapability,
)
from governor_core.policy.names import QualifiedTool
from governor_core.ports.model import MODEL_PORT, ModelClient, ModelRequest
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec, PhaseStats, refuse_before_gateway
from governor_core.ports.tools import (
    ToolAuthorizationError,
    ToolLimitError,
    ToolSession,
    ToolSessionError,
    qualified_name,
)
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_core.types.messages import (
    Block,
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
)
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_runtime.finish import SignalTransition
from governor_runtime.jobs import JOB_STATUS_TOOL

__all__ = [
    "KICKOFF",
    "MAX_TOOL_RESULT_CHARS",
    "REFERENCE_CAPABILITIES",
    "REPROMPT",
    "ReferenceRuntime",
    "SessionOpener",
]

_log = logging.getLogger(__name__)

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]
"""Opens the visit's session on ``spec.mcp_url`` with ``spec.token``."""

MAX_TOOL_RESULT_CHARS = 30_000
"""GOVERNOR's ``_MAX_TOOL_RESULT_CHARS``: longer results are cut for the model
(the full text still reaches the gates and the event)."""

KICKOFF = "Begin the phase. Call tools to do its work, then call the finish tool."
"""The opening user turn when the spec carries no messages."""

REPROMPT = "Please call a tool or signal_transition to proceed."
"""GOVERNOR's re-prompt after a turn with no tool call."""

REFERENCE_CAPABILITIES: frozenset[RuntimeCapability] = frozenset(RuntimeCapability)
"""The reference runtime honours every hook point and decision."""


@dataclass(slots=True)
class _Visit:
    """The mutable state of one visit."""

    spec: PhaseSpec
    ledger: BudgetLedger
    model: ModelClient
    """The runtime's model behind a budget breaker on ``ledger``."""
    tools: tuple[ToolSpec, ...]
    messages: list[Message]
    cost: Cost = Cost()
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    invalid_triggers: int = 0
    finish_rejections: int = 0
    """Finish calls rejected in a row; a successful tool call resets it."""
    called: set[QualifiedTool] = field(default_factory=set)
    pending: list[Section] = field(default_factory=list)

    def context(self) -> GateContext:
        spec = self.spec
        return GateContext(
            run_id=spec.run_id,
            phase=spec.phase,
            visit=spec.visit,
            turn=self.turns,
            tool_calls=self.tool_calls,
            triggers=spec.triggers,
            finish_rejections=self.finish_rejections,
        )

    def stats(self) -> PhaseStats:
        return PhaseStats(
            turns=self.turns,
            tool_calls=self.tool_calls,
            tool_errors=self.tool_errors,
            invalid_triggers=self.invalid_triggers,
        )


class _Ended(Exception):
    """Unwinds the loop with the visit's outcome."""

    def __init__(self, outcome: PhaseOutcome) -> None:
        self.outcome = outcome


class ReferenceRuntime:
    """Runs one phase visit to an outcome. Satisfies ``AgentRuntime``.

    ``open_session`` opens the visit's gateway session; ``bus`` receives the
    visit's ``ToolCalled`` events. ``success_trigger`` is the lifecycle's,
    for the directive's required-tools rule. ``clock`` drives the budget
    ledger's deadline; the call timeouts use the event loop's clock.
    """

    def __init__(
        self,
        model: ModelClient,
        open_session: SessionOpener,
        bus: EventBus,
        *,
        success_trigger: str = "success",
        max_tokens: int = 4096,
        job_status_tool: str = JOB_STATUS_TOOL,
        max_tool_result_chars: int = MAX_TOOL_RESULT_CHARS,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._model = model
        self._open_session = open_session
        self._bus = bus
        self._success_trigger = success_trigger
        self._max_tokens = max_tokens
        self._job_status_tool = job_status_tool
        self._max_chars = max_tool_result_chars
        self._clock = clock

    @property
    def capabilities(self) -> frozenset[RuntimeCapability]:
        return REFERENCE_CAPABILITIES

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
        ledger = BudgetLedger(spec.budgets, deadline=spec.deadline, clock=self._clock)
        try:
            async with self._open_session(spec) as session:
                listed = await self._bounded(ledger, session.list_tools())
                visit = _Visit(
                    spec=spec,
                    ledger=ledger,
                    model=decorate(
                        self._model,
                        BudgetBreaker(ledger, MODEL_METER),
                        port=MODEL_PORT.name,
                        methods=("complete",),
                    ),
                    tools=(*listed, spec.finish_tool),
                    messages=list(spec.messages)
                    or [_user(Section(text=KICKOFF, source=Source.INSTRUCTION, key="kickoff"))],
                )
                try:
                    while True:
                        await self._turn(visit, session, hooks.gates)
                except _Ended as ended:
                    return ended.outcome
        except _Ended as ended:
            # The deadline passed while the session was opening or listing.
            return ended.outcome

    # ----- one turn ---------------------------------------------------------

    async def _turn(self, visit: _Visit, session: ToolSession, gates: Sequence[PhaseGate]) -> None:
        self._check_budget(visit)
        decision, gate = _ask(
            gates,
            lambda g: g.before_model(
                BeforeModel(context=visit.context(), messages=tuple(visit.messages))
            ),
        )
        self._apply(visit, decision, gate)
        self._flush_pending(visit)

        request = ModelRequest(
            model=visit.spec.model,
            system=visit.spec.system,
            messages=tuple(visit.messages),
            tools=visit.tools,
            max_tokens=self._max_tokens,
        )
        try:
            response = await self._bounded(visit.ledger, visit.model.complete(request), visit)
        except BudgetExhaustedError as exc:
            # The check above applies the same rule, but the before_model
            # gates run in between and the clock moves, so a deadline can
            # pass before the breaker reserves: end the visit cleanly.
            raise _Ended(self._exhausted(visit, exc.dimension)) from None
        # The breaker charged the turn and the cost to the ledger.
        visit.turns += 1
        visit.cost = visit.cost + response.cost
        visit.messages.append(response.message)

        decision, gate = _ask(
            gates, lambda g: g.after_model(AfterModel(context=visit.context(), response=response))
        )
        self._apply(visit, decision, gate)

        calls = response.message.tool_calls
        if not calls:
            visit.pending.insert(0, Section(text=REPROMPT, source=Source.GATE, key="reprompt"))
            self._flush_pending(visit)
            return

        results: list[Block] = []
        try:
            for call in calls:
                result = await self._run_call(visit, session, gates, call)
                results.append(ToolResultBlock(call_id=call.id, result=self._for_model(result)))
        finally:
            # Keep the conversation well formed even when a call ended the visit.
            answered = {b.call_id for b in results if isinstance(b, ToolResultBlock)}
            for call in calls:
                if call.id not in answered:
                    results.append(
                        ToolResultBlock(
                            call_id=call.id,
                            result=ToolResult(text="Not run: the phase ended.", is_error=True),
                        )
                    )
            visit.messages.append(Message(role=Role.USER, content=(*results, *visit.pending)))
            visit.pending.clear()

    async def _run_call(
        self, visit: _Visit, session: ToolSession, gates: Sequence[PhaseGate], call: ToolCall
    ) -> ToolResult:
        is_finish = call.name == visit.spec.finish_tool.name
        if is_finish and call.arguments.get("trigger") not in visit.spec.triggers:
            # Counted before the gates, so the call that trips
            # InvalidTriggerGate is counted too (GOVERNOR's
            # invalid_trigger_count, the phase span's in 1.6).
            visit.invalid_triggers += 1
        decision, gate = _ask(
            gates, lambda g: g.before_tool(BeforeTool(context=visit.context(), call=call))
        )
        self._apply(visit, decision, gate)
        if is_finish:
            rejection = self._finish(visit, call)  # returns only to reject the call
            visit.finish_rejections += 1
            return rejection

        result, tool = await self._call_or_refuse(visit, session, call)
        if result.is_error:
            visit.tool_errors += 1
        else:
            visit.finish_rejections = 0
        if tool is not None:
            visit.called.add(tool)
        # ``tool`` is None exactly when the call was refused here, before the gateway.
        self._publish(visit, call, result, reached_gateway=tool is not None)

        decision, gate = _ask(
            gates,
            lambda g: g.after_tool(AfterTool(context=visit.context(), call=call, result=result)),
        )
        self._apply(visit, decision, gate)
        return result

    async def _call_or_refuse(
        self, visit: _Visit, session: ToolSession, call: ToolCall
    ) -> tuple[ToolResult, QualifiedTool | None]:
        """Call the tool through the gateway, or refuse it here (unknown or forbidden).

        A refusal is an error result like any other, so the gates count it, but
        it reaches no gateway and spends no tool-call budget. ``tool`` is
        ``None`` exactly when the call was refused here (a name that does not
        parse, or a tool the directive forbids), so it never reached the
        gateway.
        """
        refused = refuse_before_gateway(call, visit.spec.directive)
        if refused is not None:
            return refused, None
        tool = qualified_name(call.name)

        counted = tool.tool != self._job_status_tool
        if counted:
            self._check_budget(visit, tool_call=True)
        try:
            result = await self._bounded(visit.ledger, session.call_tool(call), visit)
        except ToolLimitError as exc:
            result = ToolResult(
                text=f"The gateway refused {exc.tool}: this phase's tool-call budget is spent.",
                is_error=True,
            )
        except ToolAuthorizationError as exc:
            result = ToolResult(
                text=f"The gateway denied {exc.tool}: this phase may not call it.", is_error=True
            )
        except ToolSessionError as exc:
            result = ToolResult(text=f"The call to {tool} failed: {exc}", is_error=True)
        if counted:
            visit.tool_calls += 1
            visit.ledger.charge(Spend(tool_calls=1))
        return result, tool

    def _finish(self, visit: _Visit, call: ToolCall) -> ToolResult:
        spec = visit.spec
        try:
            signal = SignalTransition.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolResult(
                text=(
                    f"{call.name} rejected: its arguments do not parse ({exc.error_count()} "
                    f"error(s): {_first_error(exc)}). Send a trigger, your reasoning, and "
                    "optionally a directive whose tools are 'target/tool' names."
                ),
                is_error=True,
            )
        if signal.trigger not in spec.triggers:
            return ToolResult(
                text=(
                    f"{call.name} rejected: trigger '{signal.trigger}' is not a valid "
                    f"transition for phase {spec.phase}. Valid triggers for this phase: "
                    f"{list(spec.triggers)}. Re-emit {call.name} with one of them."
                ),
                is_error=True,
            )
        missing = self._missing_required(visit, signal.trigger)
        if missing:
            others = [t for t in spec.triggers if t != self._success_trigger]
            return ToolResult(
                text=(
                    f"{call.name}(trigger='{signal.trigger}') rejected. The inbound directive "
                    f"from the prior backtrack requires these tools to be called in this phase "
                    f"first: {missing}. Call them now, or signal one of this phase's other "
                    f"triggers {others} with a new directive if the plan is no longer viable."
                ),
                is_error=True,
            )
        raise _Ended(
            PhaseOutcome(
                trigger=signal.trigger,
                directive=signal.directive,
                summary=signal.reasoning,
                cost=visit.cost,
                stats=visit.stats(),
            )
        )

    def _missing_required(self, visit: _Visit, trigger: str) -> list[str]:
        directive: BacktrackDirective | None = visit.spec.directive
        if directive is None or trigger != self._success_trigger:
            return []
        return sorted(str(t) for t in directive.required_tools - visit.called)

    # ----- decisions, budgets and events -------------------------------------

    def _apply(self, visit: _Visit, decision: GateDecision, gate: str | None) -> None:
        if isinstance(decision, Exit):
            _log.info(
                "Phase %s visit %d: gate %s exits with %s (%s)",
                visit.spec.phase,
                visit.spec.visit,
                gate,
                decision.trigger,
                decision.reason,
            )
            raise _Ended(
                PhaseOutcome(
                    trigger=decision.trigger,
                    directive=decision.directive,
                    summary=decision.reason,
                    exited_by=gate,
                    cost=visit.cost,
                    stats=visit.stats(),
                )
            )
        if isinstance(decision, Inject):
            visit.pending.extend(decision.sections)

    def _flush_pending(self, visit: _Visit) -> None:
        """Add pending sections to the conversation before the next model call."""
        if not visit.pending:
            return
        last = visit.messages[-1] if visit.messages else None
        if last is not None and last.role is Role.USER:
            visit.messages[-1] = Message(role=Role.USER, content=(*last.content, *visit.pending))
        else:
            visit.messages.append(Message(role=Role.USER, content=tuple(visit.pending)))
        visit.pending.clear()

    def _check_budget(self, visit: _Visit, *, tool_call: bool = False) -> None:
        # A spent tool-call budget still lets the model finish: it ends the
        # visit only when the model next asks for a counted call. The model
        # meter ignores the same dimension, so this check and the breaker agree.
        ignore = () if tool_call else MODEL_METER.ignores
        dimension = visit.ledger.exhausted(ignore=ignore)
        if dimension is not None:
            raise _Ended(self._exhausted(visit, dimension))

    def _exhausted(self, visit: _Visit, dimension: BudgetDimension) -> PhaseOutcome:
        _log.info(
            "Phase %s visit %d: the %s budget is spent.",
            visit.spec.phase,
            visit.spec.visit,
            dimension.value,
        )
        return PhaseOutcome(exhausted=dimension, cost=visit.cost, stats=visit.stats())

    async def _bounded[T](
        self, ledger: BudgetLedger, work: Awaitable[T], visit: _Visit | None = None
    ) -> T:
        """Await ``work``, ending the visit if the deadline passes first."""
        deadline = ledger.deadline
        if deadline is None:
            return await work
        remaining = (deadline - self._clock()).total_seconds()
        scope = asyncio.timeout(max(remaining, 0.0))
        try:
            async with scope:
                return await work
        except TimeoutError:
            if not scope.expired():
                # The call's own timeout (such as the worker's per-call
                # ``Timeout`` decorator), not the deadline: let it fail the visit.
                raise
            if visit is None:
                raise _Ended(PhaseOutcome(exhausted=BudgetDimension.DEADLINE)) from None
            raise _Ended(self._exhausted(visit, BudgetDimension.DEADLINE)) from None

    def _publish(
        self, visit: _Visit, call: ToolCall, result: ToolResult, *, reached_gateway: bool
    ) -> None:
        spec = visit.spec
        self._bus.publish(
            ToolCalled(
                run_id=spec.run_id,
                origin=Origin.WORKER,
                occurred_at=self._clock(),
                phase=spec.phase,
                visit=spec.visit,
                call_id=call.id,
                tool=call.name,
                is_error=result.is_error,
                structured_content=result.structured_content,
                refusal_code=result.refusal_code,
                reached_gateway=reached_gateway,
                # Previews for the phase span's tool log (span contract, 1.6).
                arguments_preview=json.dumps(call.arguments, sort_keys=True, default=str),
                result_preview=result.text,
            )
        )

    def _for_model(self, result: ToolResult) -> ToolResult:
        text = result.text
        if len(text) <= self._max_chars:
            return result
        cut = f"{text[: self._max_chars]}\n\n[... truncated, {len(text):,} chars total]"
        return result.model_copy(update={"text": cut})


def _ask(
    gates: Iterable[PhaseGate], ask: Callable[[PhaseGate], GateDecision]
) -> tuple[GateDecision, str | None]:
    """Run the chain as ``PhaseHooks`` does, and also say which gate exited."""
    sections: list[Section] = []
    for gate in gates:
        decision = ask(gate)
        if isinstance(decision, Exit):
            return decision, gate.name
        if isinstance(decision, Inject):
            sections.extend(decision.sections)
    if sections:
        return Inject(sections=tuple(sections)), None
    return CONTINUE, None


def _user(section: Section) -> Message:
    return Message(role=Role.USER, content=(section,))


def _first_error(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(p) for p in first.get("loc", ())) or "arguments"
    return f"{where}: {first.get('msg', '')}"
