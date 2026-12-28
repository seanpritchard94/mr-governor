"""``AgentRuntime`` on Pydantic AI (plan 7.1), on the mapping spike S3 recorded (record 0003).

One visit is one ``Agent.run``. The pieces:

- **Prompt.** Every ``PhaseSpec.system`` section, rendered and in order, is
  one of the agent's ``instructions``, which Pydantic AI joins into the system
  text unchanged. ``spec.messages`` become the message history; with none,
  the run opens with :data:`KICKOFF`, as the reference runtime does.
- **Tools.** :class:`_GatewayToolset` serves the tools of the visit's
  ``ToolSession``, the same token-bearing MCP session the reference runtime
  uses (opened by the composition root, so it polls job handles, renews the
  token and classifies denials the same way). Tool names go to the model in
  wire form (``target__tool``). Each tool runs alone (``sequential``), in the
  order the model asked for them, as in the reference runtime.
- **The finish tool** is Pydantic AI's structured output
  (``ToolOutput(StructuredDict(spec.finish_tool schema))``), so a run ends
  only when the model calls it. The runtime rejects a call whose trigger the
  phase does not declare, whose arguments do not parse, or (for the success
  trigger) that comes before every tool ``spec.directive`` requires; the
  model sees the rejection and may try again (a duty of every runtime,
  record 0003 note 2).
  It counts the rejections in a row (a successful tool call resets the
  count) in ``GateContext.finish_rejections``, for ``RejectedFinishGate``.
- **Text answers.** Beside the finish tool the agent has a text output
  (``TextOutput``) that never ends the run: it re-prompts with
  :data:`REPROMPT`, as the reference runtime does. With text allowed,
  Pydantic AI sends ``tool_choice: auto`` rather than forcing a tool call,
  so the model may fall silent and ``SilenceGate`` can end the visit
  (record 0027; record 0024 found the forced tool use).
- **Gates.** :class:`_GateCapability` asks ``before_model`` and
  ``after_model`` from Pydantic AI's model-request hooks, and ``before_tool``
  for the finish tool from its output-validation hook (never ``after_tool``,
  as the visit ends). For every other tool the toolset's own call wrapper
  asks ``before_tool`` and ``after_tool``: Pydantic AI skips its tool hooks
  when a call fails (record 0003 note 6), and one wrapper keeps both paths
  alike. ``Inject`` becomes ``RunContext.enqueue``, which places the text in
  the request being prepared (from ``before_model``) or right after the
  call's result (from a tool); an ``Inject`` from ``before_tool`` still runs
  the call. ``Exit`` records the outcome on the visit and calls
  ``RunContext.cancel``; once a visit has an outcome no further tool reaches
  the gateway.
- **Budgets.** A :class:`~governor_core.budget.BudgetLedger` over
  ``spec.budgets`` and ``spec.deadline``, as in the reference runtime. Each
  model request runs through the core's
  :class:`~governor_core.decorators.BudgetBreaker`, which counts the turn,
  charges the catalog cost of the response and, under a cost limit, lets one
  model request run at a time (plan 3.5), so a visit overshoots its cost
  budget by at most one call. Tool calls are counted against the ledger by
  the toolset, job-status polls excluded (the session polls inside one
  call). The deadline is the run's ``timeout``. Pydantic AI's own usage
  limits are switched off and its retry budgets set above the gates' limits
  (record 0003, "Retry budgets"); if one still runs out the visit ends with
  the turns budget exhausted.
- **Failures.** A tool's error, a gateway denial and a session failure are
  failed tool results the model sees (``ToolFailed``, which adds no retry
  text and spends no retry budget). A model call that fails raises out of
  ``run_phase`` as :class:`~governor_core.ports.model.ModelError`; the
  runtime adds no retry.
- **Trace context.** The run executes under the context extracted from
  ``spec.span_context``, and the model's HTTP client writes it into every
  request (:mod:`governor_runtime_pydantic_ai.model`).
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, cast

import anyio
import pydantic_ai
from opentelemetry import context as otel_context
from opentelemetry import propagate
from pydantic import ValidationError
from pydantic_ai import Agent, RunContext, StructuredDict, TextOutput, ToolOutput
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelRetry,
    OutputRetriesExceeded,
    RunCancelled,
    RunTimedOut,
    SkipModelRequest,
    ToolFailed,
    ToolRetriesExceeded,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    ModelMessage,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.messages import ModelRequest as PaiRequest
from pydantic_ai.messages import ModelResponse as PaiResponse
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.usage import UsageLimits
from pydantic_core import SchemaValidator, core_schema

from governor_core.budget import (
    BudgetDimension,
    BudgetExhaustedError,
    BudgetLedger,
    Spend,
    utc_now,
)
from governor_core.decorators import MODEL_METER, BudgetBreaker, Meter
from governor_core.decorators.base import Interceptor, PortCall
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
from governor_core.model_catalog import (
    ModelCatalog,
    ModelEntry,
    ModelKind,
    UnknownModelError,
    default_model_catalog,
)
from governor_core.policy.names import QualifiedTool
from governor_core.ports.model import MODEL_PORT
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec, PhaseStats, refuse_before_gateway
from governor_core.ports.tools import (
    ToolAuthorizationError,
    ToolLimitError,
    ToolSession,
    ToolSessionError,
    qualified_name,
)
from governor_core.types.cost import Cost
from governor_core.types.finish import SignalTransition
from governor_core.types.messages import (
    Block,
    Message,
    Role,
    Section,
    Source,
    ToolResultBlock,
    render_sections,
)
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_mcp_kit.protocol import JOB_STATUS_TOOL
from governor_runtime_pydantic_ai.convert import (
    MAX_TOOL_RESULT_CHARS,
    history,
    instructions,
    model_response,
    result_text,
)
from governor_runtime_pydantic_ai.model import (
    GatewayModel,
    ModelFactory,
    PydanticAIModelError,
    PydanticAIModelRefused,
)
from governor_runtime_pydantic_ai.names import QUALIFIED_NAME, ToolNames

__all__ = [
    "KICKOFF",
    "PYDANTIC_AI_CAPABILITIES",
    "REPROMPT",
    "RETRY_HEADROOM",
    "PydanticAIRuntime",
    "SessionOpener",
]

_log = logging.getLogger(__name__)

# Pydantic AI shows a first-run banner and, with it, starts a daily version
# check against info.pydantic.dev. The worker's only egress is the gateway, so
# neither may run (record 0003, "Worker egress"). Both switches are set when
# the adapter loads, before any agent runs; an image that ships the adapter
# should still set PYDANTIC_AI_NO_VERSION_CHECK=1 in its environment.
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
pydantic_ai.BANNER_ENABLED = False

type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]
"""Opens the visit's session on ``spec.mcp_url`` with ``spec.token``."""

KICKOFF = "Begin the phase. Call tools to do its work, then call the finish tool."
"""The opening user turn when the spec carries no messages (the reference runtime's)."""

RETRY_HEADROOM = 100
"""Pydantic AI's tool and output retry budgets. Far above the gates' limits
(three silent turns, three invalid triggers), so the gates and the turn budget
decide when a visit stops, not Pydantic AI (record 0003, "Retry budgets")."""

PYDANTIC_AI_CAPABILITIES: frozenset[RuntimeCapability] = frozenset(RuntimeCapability)
"""Every hook point and decision maps onto Pydantic AI 2.84 (record 0003)."""

_NOT_RUN = "Not run: the phase ended."
REPROMPT = "Please call a tool or signal_transition to proceed."
"""The re-prompt after a turn with no tool call: the reference runtime's words
(GOVERNOR's), sent as the text output's retry (record 0027)."""

_ANY_ARGS = SchemaValidator(
    schema=core_schema.dict_schema(core_schema.str_schema(), core_schema.any_schema())
)
"""The gateway and the tool server check arguments, so the toolset passes any object."""


# ----- the visit -------------------------------------------------------------


@dataclass(slots=True)
class _Visit:
    """The mutable state of one visit: the run's deps, so every hook can reach it."""

    spec: PhaseSpec
    gates: tuple[PhaseGate, ...]
    session: ToolSession
    ledger: BudgetLedger
    entry: ModelEntry
    names: ToolNames
    tools: dict[str, ToolSpec]
    """The gateway's tools by wire name."""
    messages: list[Message]
    """The conversation as gates see it, in the canonical format."""
    success_trigger: str
    cost: Cost = Cost()
    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    invalid_triggers: int = 0
    finish_rejections: int = 0
    """Finish calls rejected in a row; a successful tool call resets it."""
    called: set[QualifiedTool] = field(default_factory=set)
    pending: list[Block] = field(default_factory=list)
    """Blocks for the next user turn: tool results, rejections and injected sections."""
    unlisted: dict[str, str] = field(default_factory=dict)
    """The result text of each call to a tool the visit did not list, by call id,
    to show the model in place of Pydantic AI's own retry text."""
    charge: Decimal | None = None
    """The cost of the model response the budget breaker has yet to charge."""
    outcome: PhaseOutcome | None = None
    """Set when a gate exits, a budget is spent or the finish call is accepted."""

    breaker: BudgetBreaker = field(init=False)
    """The budget breaker every model request of the visit runs through."""

    def __post_init__(self) -> None:
        meter = Meter(
            reserve=MODEL_METER.reserve,
            charge=lambda call, result: _model_spend(self),
            ignores=MODEL_METER.ignores,
            cost_known_up_front=False,
        )
        self.breaker = BudgetBreaker(self.ledger, meter)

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

    def exhausted(self, dimension: BudgetDimension) -> PhaseOutcome:
        _log.info(
            "Phase %s visit %d: the %s budget is spent.",
            self.spec.phase,
            self.spec.visit,
            dimension.value,
        )
        return PhaseOutcome(exhausted=dimension, cost=self.cost, stats=self.stats())

    def end(self, ctx: RunContext[_Visit], outcome: PhaseOutcome) -> None:
        """End the visit with ``outcome`` (the first one set wins)."""
        if self.outcome is None:
            self.outcome = outcome
        ctx.cancel()

    def flush(self) -> None:
        """Move pending blocks into the conversation before the next model call."""
        if not self.pending:
            return
        last = self.messages[-1] if self.messages else None
        if last is not None and last.role is Role.USER:
            self.messages[-1] = Message(role=Role.USER, content=(*last.content, *self.pending))
        else:
            self.messages.append(Message(role=Role.USER, content=tuple(self.pending)))
        self.pending.clear()

    def take_charge(self) -> Decimal | None:
        charge, self.charge = self.charge, None
        return charge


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


def _exit_outcome(visit: _Visit, decision: Exit, gate: str | None) -> PhaseOutcome:
    _log.info(
        "Phase %s visit %d: gate %s exits with %s (%s)",
        visit.spec.phase,
        visit.spec.visit,
        gate,
        decision.trigger,
        decision.reason,
    )
    return PhaseOutcome(
        trigger=decision.trigger,
        directive=decision.directive,
        summary=decision.reason,
        exited_by=gate,
        cost=visit.cost,
        stats=visit.stats(),
    )


def _empty_response(visit: _Visit) -> PaiResponse:
    return PaiResponse(parts=[TextPart("")], model_name=visit.entry.id)


# ----- gates at the model and the finish tool ----------------------------------


class _GateCapability(AbstractCapability[_Visit]):
    """The budget breaker around each model request, and the gates at Pydantic AI's hooks.

    ``toolset`` is the visit's gateway toolset: a call to a tool name the visit
    did not list goes through its call path from ``after_model_request``
    (:meth:`_GatewayToolset.unlisted`), since Pydantic AI answers an unknown
    name itself and runs no tool hook for it.
    """

    def __init__(self, toolset: _GatewayToolset) -> None:
        self._toolset = toolset

    async def wrap_model_request(
        self,
        ctx: RunContext[_Visit],
        *,
        request_context: ModelRequestContext,
        handler: Callable[[ModelRequestContext], Awaitable[PaiResponse]],
    ) -> PaiResponse:
        visit = ctx.deps
        if visit.outcome is not None:
            ctx.cancel()
            await anyio.sleep(0)  # let the cancellation land
            return _empty_response(visit)
        try:
            response = await visit.breaker(
                PortCall(port=MODEL_PORT.name, method="complete"),
                lambda: handler(request_context),
            )
        except BudgetExhaustedError as exc:
            visit.end(ctx, visit.exhausted(exc.dimension))
            # Let the cancellation land before Pydantic AI acts on the answer.
            await anyio.sleep(0)
            return _empty_response(visit)
        return cast(PaiResponse, response)

    async def before_model_request(
        self, ctx: RunContext[_Visit], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        visit = ctx.deps
        visit.flush()
        _show_unlisted(visit, request_context.messages)
        decision, gate = _ask(
            visit.gates,
            lambda g: g.before_model(
                BeforeModel(context=visit.context(), messages=tuple(visit.messages))
            ),
        )
        if isinstance(decision, Exit):
            # From before_model the call is not made (governor_core.hooks).
            visit.end(ctx, _exit_outcome(visit, decision, gate))
            raise SkipModelRequest(_empty_response(visit))
        if isinstance(decision, Inject):
            ctx.enqueue(render_sections(decision.sections))  # into this request
            visit.pending.extend(decision.sections)
            visit.flush()
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[_Visit],
        *,
        request_context: ModelRequestContext,
        response: PaiResponse,
    ) -> PaiResponse:
        visit = ctx.deps
        canonical = model_response(response, visit.names, visit.entry)
        visit.turns += 1
        visit.cost = visit.cost + canonical.cost
        visit.charge = canonical.cost.usd
        visit.messages.append(canonical.message)
        if not canonical.message.tool_calls:
            visit.pending.append(Section(text=REPROMPT, source=Source.GATE, key="reprompt"))
        decision, gate = _ask(
            visit.gates,
            lambda g: g.after_model(AfterModel(context=visit.context(), response=canonical)),
        )
        if isinstance(decision, Exit):
            visit.end(ctx, _exit_outcome(visit, decision, gate))
            return response
        if isinstance(decision, Inject):
            ctx.enqueue(render_sections(decision.sections))
            visit.pending.extend(decision.sections)
        for part in response.parts:
            if isinstance(part, ToolCallPart) and self._toolset.is_unlisted(part.tool_name):
                await self._toolset.unlisted(ctx, part)
        return response

    async def before_output_validate(
        self, ctx: RunContext[_Visit], *, output_context: Any, output: Any
    ) -> Any:
        # Any: Pydantic AI's raw output, here the finish tool's arguments.
        visit = ctx.deps
        spec = visit.spec
        part = output_context.tool_call
        if part is None or part.tool_name != spec.finish_tool.name or visit.outcome is not None:
            return output
        arguments = output if isinstance(output, dict) else part.args_as_dict()
        call = ToolCall(id=part.tool_call_id, name=spec.finish_tool.name, arguments=arguments)
        if call.arguments.get("trigger") not in spec.triggers:
            # Counted before the gates, so the call that trips InvalidTriggerGate
            # is counted too (the phase span's invalid_trigger_count).
            visit.invalid_triggers += 1
        decision, gate = _ask(
            visit.gates, lambda g: g.before_tool(BeforeTool(context=visit.context(), call=call))
        )
        if isinstance(decision, Exit):
            visit.end(ctx, _exit_outcome(visit, decision, gate))
            return output
        held = decision.sections if isinstance(decision, Inject) else ()
        rejection, signal = _check_finish(visit, call)
        if rejection is not None:
            visit.finish_rejections += 1
            visit.pending.append(
                ToolResultBlock(call_id=call.id, result=ToolResult(text=rejection, is_error=True))
            )
            if held:
                ctx.enqueue(render_sections(held))
                visit.pending.extend(held)
            raise ModelRetry(rejection)
        assert signal is not None
        visit.outcome = PhaseOutcome(
            trigger=signal.trigger,
            directive=signal.directive,
            summary=signal.reasoning,
            cost=visit.cost,
            stats=visit.stats(),
        )
        return output


def _reprompt_text(ctx: RunContext[_Visit], text: str) -> dict[str, Any]:
    """The text output: never a finish. Re-prompt, so ``SilenceGate`` decides when to stop.

    A text answer after a gate or a budget ended the visit (the cancellation
    has yet to land) ends the run instead; ``run_phase`` returns the visit's
    outcome and ignores this value.
    """
    # Any: the agent's output type, the finish tool's arguments.
    if ctx.deps.outcome is not None:
        return {}
    raise ModelRetry(REPROMPT)


def _show_unlisted(visit: _Visit, messages: Sequence[ModelMessage]) -> None:
    """Show the model the result of each call to a tool the visit did not list.

    Pydantic AI answers such a call with its own retry prompt ("Unknown tool
    name"). The call has already run through the toolset's path
    (:meth:`_GatewayToolset.unlisted`), so the prompt becomes a failed tool
    return with that path's text: the gateway's denial, or the local refusal
    of a name that is not ``target/tool``, as the reference runtime shows it.
    The messages are Pydantic AI's history, shared with this request, so the
    replacement lasts for the rest of the visit.
    """
    if not visit.unlisted:
        return
    for message in messages:
        if not isinstance(message, PaiRequest):
            continue
        parts = list(message.parts)
        for index, part in enumerate(parts):
            # Pydantic AI 2.84 answers with a retried tool return; older ones with a retry prompt.
            if isinstance(part, ToolReturnPart) and part.outcome == "success":
                continue
            if not isinstance(part, ToolReturnPart | RetryPromptPart) or part.tool_name is None:
                continue
            text = visit.unlisted.pop(part.tool_call_id, None)
            if text is not None:
                parts[index] = ToolReturnPart(
                    tool_name=part.tool_name,
                    content=text,
                    tool_call_id=part.tool_call_id,
                    outcome="failed",
                )
        # The message object is the history's own, so this lasts past this request.
        message.parts = parts


def _model_spend(visit: _Visit) -> Spend:
    charge = visit.take_charge()
    # No response was priced (a gate ended the visit before the call): no turn.
    return Spend() if charge is None else Spend(turns=1, cost_usd=charge)


def _check_finish(visit: _Visit, call: ToolCall) -> tuple[str | None, SignalTransition | None]:
    """The rejection for a finish call, or the parsed call. The reference runtime's rules and words."""
    spec = visit.spec
    name = call.name
    try:
        signal = SignalTransition.model_validate(call.arguments)
    except ValidationError as exc:
        return (
            f"{name} rejected: its arguments do not parse ({exc.error_count()} error(s): "
            f"{_first_error(exc)}). Send a trigger, your reasoning, and optionally a "
            "directive whose tools are 'target/tool' names."
        ), None
    if signal.trigger not in spec.triggers:
        return (
            f"{name} rejected: trigger '{signal.trigger}' is not a valid transition for phase "
            f"{spec.phase}. Valid triggers for this phase: {list(spec.triggers)}. Re-emit "
            f"{name} with one of them."
        ), None
    directive = spec.directive
    if directive is not None and signal.trigger == visit.success_trigger:
        missing = sorted(str(t) for t in directive.required_tools - visit.called)
        if missing:
            others = [t for t in spec.triggers if t != visit.success_trigger]
            return (
                f"{name}(trigger='{signal.trigger}') rejected. The inbound directive from the "
                f"prior backtrack requires these tools to be called in this phase first: "
                f"{missing}. Call them now, or signal one of this phase's other triggers "
                f"{others} with a new directive if the plan is no longer viable."
            ), None
    return None, signal


def _first_error(exc: ValidationError) -> str:
    first = exc.errors()[0]
    where = ".".join(str(p) for p in first.get("loc", ())) or "arguments"
    return f"{where}: {first.get('msg', '')}"


# ----- the gateway's tools ----------------------------------------------------


class _GatewayToolset(AbstractToolset[_Visit]):
    """The visit's ``ToolSession`` as a Pydantic AI toolset, with the tool gates in its call wrapper."""

    def __init__(
        self,
        visit: _Visit,
        bus: EventBus,
        *,
        clock: Callable[[], datetime],
        job_status_tool: str,
        max_chars: int,
    ) -> None:
        self._tools = {
            wire: ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=wire,
                    description=spec.description,
                    parameters_json_schema=copy.deepcopy(spec.input_schema),
                    sequential=True,
                    metadata={QUALIFIED_NAME: spec.name},
                ),
                max_retries=RETRY_HEADROOM,
                args_validator=_ANY_ARGS,
            )
            for wire, spec in visit.tools.items()
        }
        self._finish = visit.names.to_wire(visit.spec.finish_tool.name)
        self._bus = bus
        self._clock = clock
        self._job_status_tool = job_status_tool
        self._max_chars = max_chars

    @property
    def id(self) -> str:
        return "mr-governor-gateway"

    async def get_tools(self, ctx: RunContext[_Visit]) -> dict[str, ToolsetTool[_Visit]]:
        return self._tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[_Visit],
        tool: ToolsetTool[_Visit],
    ) -> str:
        # Any: tool arguments are model-generated JSON, checked downstream.
        return await self._run(ctx, name, tool_args, ctx.tool_call_id)

    def is_unlisted(self, wire: str) -> bool:
        """Whether ``wire`` names neither one of the visit's tools nor the finish tool."""
        return wire not in self._tools and wire != self._finish

    async def unlisted(self, ctx: RunContext[_Visit], part: ToolCallPart) -> None:
        """Run a call to a tool the visit did not list through the same path as a listed one.

        Pydantic AI answers such a call itself, with a retry prompt, and runs no
        tool hook for it (review queue, 7.1 item 12). Here the tool gates see it,
        and it is handled as the reference runtime handles it: a name that is
        not a qualified ``target/tool`` name (any wire name the visit did not
        offer) is refused locally, and one that is goes to the gateway, which
        denies it. Either way it is counted as a tool error and published as a
        ``ToolCalled`` event, so ``ConsecutiveErrorsGate`` and the engine see the
        same visit on both runtimes. Its result goes to the gates' view of the
        conversation, and the model sees it too: the next request shows it in
        place of Pydantic AI's own retry text (:func:`_show_unlisted`).
        """
        try:
            text = await self._run(ctx, part.tool_name, part.args_as_dict(), part.tool_call_id)
        except ToolFailed as failed:
            text = failed.message
        ctx.deps.unlisted[part.tool_call_id] = text

    async def _run(
        self, ctx: RunContext[_Visit], name: str, tool_args: dict[str, Any], call_id: str | None
    ) -> str:
        # Any: tool arguments are model-generated JSON, checked downstream.
        visit = ctx.deps
        if visit.outcome is not None:
            raise ToolFailed(_NOT_RUN)
        call = ToolCall(
            id=call_id or f"call-{visit.tool_calls + 1}",
            name=visit.names.from_wire(name),
            arguments=tool_args,
        )
        decision, gate = _ask(
            visit.gates, lambda g: g.before_tool(BeforeTool(context=visit.context(), call=call))
        )
        if isinstance(decision, Exit):
            # From before_tool the call is not made (governor_core.hooks).
            visit.end(ctx, _exit_outcome(visit, decision, gate))
            raise ToolFailed(_NOT_RUN)
        # An Inject from before_tool does not skip the call: its sections go
        # after the call's result, with any from after_tool.
        sections = list(decision.sections) if isinstance(decision, Inject) else []

        result, qualified = await self._call_or_refuse(ctx, call)
        if visit.outcome is not None:
            raise ToolFailed(_NOT_RUN)  # the tool-call budget ran out
        if result.is_error:
            visit.tool_errors += 1
        else:
            visit.finish_rejections = 0
        if qualified is not None:
            visit.called.add(qualified)
        # ``qualified`` is None exactly when the call was refused here, before the gateway.
        self._publish(visit, call, result, reached_gateway=qualified is not None)

        decision, gate = _ask(
            visit.gates,
            lambda g: g.after_tool(AfterTool(context=visit.context(), call=call, result=result)),
        )
        if isinstance(decision, Exit):
            visit.end(ctx, _exit_outcome(visit, decision, gate))
        elif isinstance(decision, Inject):
            sections.extend(decision.sections)

        text = result_text(result, max_chars=self._max_chars)
        shown = result.model_copy(update={"text": text})
        visit.pending.append(ToolResultBlock(call_id=call.id, result=shown))
        if sections:
            ctx.enqueue(render_sections(sections))  # right after this call's result
            visit.pending.extend(sections)
        if result.is_error:
            raise ToolFailed(text)
        return text

    async def _call_or_refuse(
        self, ctx: RunContext[_Visit], call: ToolCall
    ) -> tuple[ToolResult, QualifiedTool | None]:
        """Call the tool through the gateway, or refuse it here (as the reference runtime does)."""
        visit = ctx.deps
        refused = refuse_before_gateway(call, visit.spec.directive)
        if refused is not None:
            return refused, None
        tool = qualified_name(call.name)

        counted = tool.tool != self._job_status_tool
        if counted:
            # A spent tool-call budget ends the visit only when the model next
            # asks for a counted call, so it can still finish.
            dimension = visit.ledger.exhausted()
            if dimension is not None:
                visit.end(ctx, visit.exhausted(dimension))
                return ToolResult(text=_NOT_RUN, is_error=True), None
        try:
            result = await visit.session.call_tool(call)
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
                arguments_preview=json.dumps(call.arguments, sort_keys=True, default=str),
                result_preview=result.text,
            )
        )


# ----- the runtime --------------------------------------------------------------


class PydanticAIRuntime:
    """Runs one phase visit on Pydantic AI. Satisfies ``AgentRuntime``.

    ``models`` opens the visit's Pydantic AI model (normally
    :class:`~governor_runtime_pydantic_ai.model.AnthropicGateway`, pointed at
    the gateway's LLM listener). ``open_session`` opens the visit's gateway
    session and ``bus`` receives its ``ToolCalled`` events, as for the
    reference runtime. ``model_interceptors`` wrap every model request, the
    first outermost: the worker passes its circuit breaker, then its per-call
    timeout (plan 3.5). ``catalog`` prices every response and must list
    ``spec.model``. ``clock`` drives the ledger's deadline.
    """

    def __init__(
        self,
        models: ModelFactory,
        open_session: SessionOpener,
        bus: EventBus,
        *,
        catalog: ModelCatalog | None = None,
        model_interceptors: Sequence[Interceptor] = (),
        success_trigger: str = "success",
        job_status_tool: str = JOB_STATUS_TOOL,
        max_tool_result_chars: int = MAX_TOOL_RESULT_CHARS,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._models = models
        self._open_session = open_session
        self._bus = bus
        self._catalog = catalog or default_model_catalog()
        self._interceptors = tuple(model_interceptors)
        self._success_trigger = success_trigger
        self._job_status_tool = job_status_tool
        self._max_chars = max_tool_result_chars
        self._clock = clock

    @property
    def capabilities(self) -> frozenset[RuntimeCapability]:
        return PYDANTIC_AI_CAPABILITIES

    async def run_phase(self, spec: PhaseSpec, hooks: PhaseHooks) -> PhaseOutcome:
        try:
            entry = self._catalog.require(spec.model, ModelKind.CHAT)
        except UnknownModelError as exc:
            raise PydanticAIModelRefused(str(exc)) from exc
        ledger = BudgetLedger(spec.budgets, deadline=spec.deadline, clock=self._clock)
        with _trace_context(spec.span_context):
            async with self._open_session(spec) as session:
                try:
                    with self._deadline_scope(ledger):
                        listed = await session.list_tools()
                except TimeoutError:
                    return PhaseOutcome(exhausted=BudgetDimension.DEADLINE)
                names = ToolNames(t.name for t in (*listed, spec.finish_tool))
                visit = _Visit(
                    spec=spec,
                    gates=hooks.gates,
                    session=session,
                    ledger=ledger,
                    entry=entry,
                    names=names,
                    tools={names.to_wire(t.name): t for t in listed},
                    messages=list(spec.messages)
                    or [
                        Message(
                            role=Role.USER,
                            content=(
                                Section(text=KICKOFF, source=Source.INSTRUCTION, key="kickoff"),
                            ),
                        )
                    ],
                    success_trigger=self._success_trigger,
                )
                async with self._models(spec, entry) as model:
                    return await self._run(visit, GatewayModel(model, self._interceptors))

    async def _run(self, visit: _Visit, model: Model) -> PhaseOutcome:
        spec = visit.spec
        finish = spec.finish_tool
        toolset = _GatewayToolset(
            visit,
            self._bus,
            clock=self._clock,
            job_status_tool=self._job_status_tool,
            max_chars=self._max_chars,
        )
        agent = Agent[_Visit, dict[str, Any]](
            model,
            deps_type=_Visit,
            output_type=[
                ToolOutput(
                    StructuredDict(
                        # Deep copies: Pydantic AI may edit a schema in place.
                        copy.deepcopy(finish.input_schema),
                        name=finish.name,
                        description=finish.description or None,
                    ),
                    name=finish.name,
                    description=finish.description or None,
                    max_retries=RETRY_HEADROOM,
                ),
                # A text output, so the model may answer in prose and Pydantic AI
                # sends tool_choice auto, as the reference runtime does; the
                # answer is re-prompted, never accepted (record 0027).
                TextOutput(_reprompt_text),
            ],
            retries={"tools": RETRY_HEADROOM, "output": RETRY_HEADROOM},
            instructions=instructions(spec.system),
            toolsets=[toolset],
            capabilities=[_GateCapability(toolset)],
        )
        past = history(spec.messages, visit.names)
        prompt = None if past else KICKOFF
        remaining = self._remaining(visit.ledger)
        if remaining is not None and remaining <= 0:
            return visit.exhausted(BudgetDimension.DEADLINE)
        try:
            await agent.run(
                prompt,
                message_history=past or None,
                deps=visit,
                usage_limits=UsageLimits(request_limit=None),
                timeout=remaining,
            )
        except RunTimedOut:
            if visit.outcome is None:
                visit.outcome = visit.exhausted(BudgetDimension.DEADLINE)
        except RunCancelled:
            if visit.outcome is None:
                raise RuntimeError(
                    "Pydantic AI cancelled the run, but nothing ended the visit"
                ) from None
        except (OutputRetriesExceeded, ToolRetriesExceeded) as exc:
            _log.info("Phase %s visit %d: %s", spec.phase, spec.visit, exc)
            if visit.outcome is None:
                visit.outcome = visit.exhausted(BudgetDimension.TURNS)
        except (ModelAPIError, UnexpectedModelBehavior) as exc:
            # The request path already raises the core's errors; this catches
            # what Pydantic AI raises around it (an unusable response, say).
            raise PydanticAIModelError(f"the model call failed: {exc}") from exc
        outcome = visit.outcome
        if outcome is None:
            raise PydanticAIModelError("the run ended without a finish call or a gate's exit")
        # Totals as they stand at the end, whatever point set the outcome.
        return outcome.model_copy(update={"cost": visit.cost, "stats": visit.stats()})

    def _remaining(self, ledger: BudgetLedger) -> float | None:
        deadline = ledger.deadline
        if deadline is None:
            return None
        return (deadline - self._clock()).total_seconds()

    @contextmanager
    def _deadline_scope(self, ledger: BudgetLedger) -> Iterator[None]:
        remaining = self._remaining(ledger)
        if remaining is None:
            yield
            return
        with anyio.fail_after(max(remaining, 0.0)):
            yield


@contextmanager
def _trace_context(carrier: dict[str, str]) -> Iterator[None]:
    """Run under the engine's phase span (W3C carrier from ``spec.span_context``)."""
    token = otel_context.attach(propagate.extract(carrier))
    try:
        yield
    finally:
        otel_context.detach(token)
