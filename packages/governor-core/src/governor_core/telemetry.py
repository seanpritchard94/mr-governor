"""The span contract: span names and ``governor.*`` attributes (plan 1.6).

Evaluators in Phoenix filter and score spans by name and attribute, so these
are an interface, like a port's protocol. They keep what GOVERNOR's
evaluators read (``evals/phoenix/`` there, the data-science pack's Phoenix
eval definitions here), and every service that opens a span builds it from
this module rather than spelling names itself:

- **Run span**, named :data:`RUN_SPAN_NAME` (``governor.workflow``, GOVERNOR's
  name, kept so ``name == 'governor.workflow'`` filters still match), of kind
  :attr:`SpanKind.RUN`. The engine opens it with :func:`run_start_attributes`
  and closes it with :func:`run_end_attributes` plus the domain's own
  attributes from its :class:`OutcomeTelemetry`.
- **Phase span**, named ``phase.<phase>`` (:func:`phase_span_name`), of kind
  :attr:`SpanKind.PHASE`, one per visit. The engine opens it with
  :func:`record_phase_start` and, after ``on_phase_end`` and
  :func:`~governor_core.engine_policy.resolve_phase_end`, closes it with
  :func:`record_phase_end`, so the trigger, target, direction and directive on
  the span are the transition that happened, and
  ``governor.phase.transition_overridden`` says whether the domain changed it
  (as GOVERNOR's ``Governor.finish_phase`` does).
- **Tool span**, named by the bare tool name (``grid_search``, not
  ``ds-tools/grid_search``) with the target in :data:`TOOL_TARGET`
  (:func:`tool_span_name`, :func:`tool_span_attributes`), so filters such as
  ``name == 'grid_search'`` still match.

Free text (the agent's reasoning, a directive's hypothesis and rationale,
tool results) goes in a span's input or output, never in attributes, so the
monitor's content policy governs it. Attributes hold filterable facts.

Everything here except the two ``record_*`` helpers is a pure function over
typed values; the helpers only write the result to a :class:`Span`.

Tool-call counts and the tool log (with the events' clipped argument and
result previews) come from the worker's tool-call events,
which are untrusted (architecture principle 6). That is fine for telemetry:
these spans steer evaluation, and nothing here is an audit record.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

from pydantic import Field

from governor_core.engine_policy import PhaseEnd, PhaseEndContext
from governor_core.events import ToolCalled, preview
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.policy.names import QualifiedTool
from governor_core.ports.monitor import Span
from governor_core.types.base import FrozenModel
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import ToolCall, ToolResult

__all__ = [
    "MODEL",
    "DecisionAttr",
    "NoOutcomeTelemetry",
    "OpenFinding",
    "OutcomeTelemetry",
    "PHASE",
    "PhaseAttr",
    "RUN_ID",
    "RUN_SPAN_NAME",
    "RunAttr",
    "SpanTelemetry",
    "TOOL_IS_ERROR",
    "TOOL_LOG_MAX_ENTRIES",
    "TOOL_QUALIFIED_NAME",
    "TOOL_TARGET",
    "phase_end_telemetry",
    "phase_span_name",
    "phase_start_telemetry",
    "record_phase_end",
    "record_phase_start",
    "record_tool_call",
    "run_end_attributes",
    "run_start_attributes",
    "tool_span_attributes",
    "tool_span_name",
]

# ----- Names ------------------------------------------------------------------

RUN_SPAN_NAME: Final = "governor.workflow"
"""The run span's name, kept from GOVERNOR's ``runner.py``."""

RUN_ID: Final = "governor.workflow_id"
"""The run id. Monitors may also publish it as their backend's session id."""

MODEL: Final = "governor.model"
"""A model id. Monitors may also publish it as their backend's model name."""

PHASE: Final = "governor.phase"
"""The phase a span belongs to (on phase and tool spans)."""

TOOL_TARGET: Final = "governor.tool.target"
"""The MCP target of a tool span (``ds-tools``); the span's name is the bare tool."""

TOOL_QUALIFIED_NAME: Final = "governor.tool.qualified_name"
"""The tool's ``target/tool`` name, for filters that need to tell targets apart."""

TOOL_IS_ERROR: Final = "governor.tool.is_error"

TOOL_LOG_MAX_ENTRIES: Final = 40
"""The phase output's tool log keeps the newest calls only (GOVERNOR's limit)."""


class PhaseAttr:
    """``governor.phase.*`` attribute keys on a phase span."""

    HAS_INBOUND_DIRECTIVE: Final = "governor.phase.has_inbound_directive"
    OPEN_FINDINGS: Final = "governor.phase.open_findings"
    PRIOR_ATTEMPTS: Final = "governor.phase.prior_attempts"
    RECALLED_MEMORIES: Final = "governor.phase.recalled_memories"
    """How many items engine priming recalled for the visit (plan 4.3)."""
    VISIT: Final = "governor.phase.visit"

    TRANSITION_TRIGGER: Final = "governor.phase.transition_trigger"
    TRANSITION_TARGET: Final = "governor.phase.transition_target"
    TRANSITION_DIRECTION: Final = "governor.phase.transition_direction"
    TRANSITION_OVERRIDDEN: Final = "governor.phase.transition_overridden"
    SPECIALIST_TRIGGER: Final = "governor.phase.specialist_trigger"
    """The visit's own trigger, recorded only when the domain overrode the exit."""
    OVERRIDE_REASON: Final = "governor.phase.override_reason"
    BUDGET_EXHAUSTED: Final = "governor.phase.budget_exhausted"
    EXITED_BY: Final = "governor.phase.exited_by"

    HAS_OUTBOUND_DIRECTIVE: Final = "governor.phase.has_outbound_directive"
    DIRECTIVE_REQUIRED_TOOLS: Final = "governor.phase.directive.required_tools"
    DIRECTIVE_FORBIDDEN_TOOLS: Final = "governor.phase.directive.forbidden_tools"

    TURNS: Final = "governor.phase.turns"
    TOOL_CALLS: Final = "governor.phase.tool_calls"
    TOOL_ERRORS: Final = "governor.phase.tool_errors"
    REPEATED_REFUSALS: Final = "governor.phase.repeated_refusals"
    INVALID_TRIGGER_COUNT: Final = "governor.phase.invalid_trigger_count"
    ENFORCED_REQUIRED_TOOLS: Final = "governor.phase.enforced_required_tools"
    UNMET_REQUIRED_TOOLS: Final = "governor.phase.unmet_required_tools"

    COST_USD: Final = "governor.phase.cost_usd"
    INPUT_TOKENS: Final = "governor.phase.input_tokens"
    OUTPUT_TOKENS: Final = "governor.phase.output_tokens"
    CACHE_READ_TOKENS: Final = "governor.phase.cache_read_tokens"
    CACHE_CREATION_TOKENS: Final = "governor.phase.cache_creation_tokens"

    # The transition check (plan 5.5): advisory, it flags and blocks nothing.
    TRANSITION_CHECK: Final = "governor.phase.transition_check"
    """``proceed``, ``flag``, ``error`` (the check raised; the run went on) or ``cancelled``
    (the run was cancelled while the check asked)."""
    TRANSITION_CHECK_FLAGS: Final = "governor.phase.transition_check.flags"
    """The uses that flagged (``transition-check``, ``transition-check.directive``)."""
    TRANSITION_CHECK_ERROR: Final = "governor.phase.transition_check.error"
    TRANSITION_CHECK_JUSTIFIED_OUTCOME: Final = "governor.phase.transition_check.justified.outcome"
    TRANSITION_CHECK_JUSTIFIED_RISK: Final = "governor.phase.transition_check.justified.risk"
    TRANSITION_CHECK_JUSTIFIED_SOURCE: Final = "governor.phase.transition_check.justified.source"
    TRANSITION_CHECK_DIRECTIVE_OUTCOME: Final = "governor.phase.transition_check.directive.outcome"
    TRANSITION_CHECK_DIRECTIVE_RISK: Final = "governor.phase.transition_check.directive.risk"
    TRANSITION_CHECK_DIRECTIVE_SOURCE: Final = "governor.phase.transition_check.directive.source"


class DecisionAttr:
    """``governor.decision.*`` attribute keys on a ``DECISION`` span (architecture 7.3).

    The ``Monitoring`` decorator opens the span and records the questions;
    the ``DecisionClient`` adapter adds what only the reply tells it, through
    :func:`~governor_core.decorators.monitoring.annotate_call_span`, and a
    fallback chain adds which link answered. A use's ``DecisionPolicy``
    (plan 5.4) opens its own policy span around those calls and records the
    thresholds, the calibration record and the action.
    """

    QUESTIONS: Final = "governor.decision.questions"
    """Each question as ``name@v<version>``, in the order asked."""
    MODEL: Final = "governor.decision.model"
    """The model the request named (the configured binding)."""
    ANSWERED_BY: Final = "governor.decision.answered_by"
    """The model the reply says answered, which can differ from the one named."""
    REQUEST_ID: Final = "governor.decision.request_id"
    """The provider's request id (TypeSafe's ``x-typesafe-request-id``), when sent."""
    HTTP_STATUS: Final = "governor.decision.http_status"
    INPUT_TOKENS: Final = "governor.decision.input_tokens"
    OUTPUT_TOKENS: Final = "governor.decision.output_tokens"
    COST_USD: Final = "governor.decision.cost_usd"
    """Metered inline from the model catalog, as a decimal string."""
    REFUSED: Final = "governor.decision.refused"
    """The names of the questions the model refused."""
    SOURCE: Final = "governor.decision.source"
    """Which link of a fallback chain answered (``decisions-api``, ``llm-judge``), or
    ``fail_mode`` when none did (plan 5.2)."""
    FALLBACK_FROM: Final = "governor.decision.fallback_from"
    """The links of a fallback chain that failed before one answered, in order."""

    # On a use's policy span, ``decision.<use>`` (plan 5.4,
    # ``governor_core.decisions``). These are what ``mrg decisions calibrate``
    # reads back, with a label annotated on the span, to fit thresholds.
    USE: Final = "governor.decision.use"
    """The use the policy span belongs to (``transition-check``)."""
    QUESTION: Final = "governor.decision.question"
    """The one question a use asks, as ``name@v<version>`` (a scalar, so it can be filtered)."""
    MODE: Final = "governor.decision.mode"
    """``enforce``, ``advisory`` or ``shadow``."""
    ADVERSE: Final = "governor.decision.adverse"
    """How the use reads an answer as adverse (``AdverseReading.label``)."""
    OUTCOME: Final = "governor.decision.outcome"
    """``clear``, ``uncertain``, ``adverse``, ``refused`` or ``unavailable``."""
    RISK: Final = "governor.decision.risk"
    """The adverse probability read from the answer the action came from (first ask)."""
    THRESHOLD_LOWER: Final = "governor.decision.threshold.lower"
    THRESHOLD_UPPER: Final = "governor.decision.threshold.upper"
    CALIBRATION: Final = "governor.decision.calibration"
    """The calibration record applied, ``<question ref>:<model>``."""
    CALIBRATION_STATUS: Final = "governor.decision.calibration.status"
    """``calibrated`` or ``provisional``."""
    ACTION: Final = "governor.decision.action"
    """What the use does: ``proceed``, ``flag`` or ``deny``, after its mode."""
    WOULD_ACT: Final = "governor.decision.would_act"
    """The action before the mode softened it (a shadow use that would have denied)."""
    ESCALATED: Final = "governor.decision.escalated"
    ESCALATION_MODEL: Final = "governor.decision.escalation.model"
    ESCALATION_RISK: Final = "governor.decision.escalation.risk"
    ESCALATION_OUTCOME: Final = "governor.decision.escalation.outcome"
    ESCALATION_CALIBRATION: Final = "governor.decision.escalation.calibration"
    """The record the escalation's answer was read against (the judge's own)."""
    ESCALATION_CALIBRATION_STATUS: Final = "governor.decision.escalation.calibration.status"
    ESCALATION_THRESHOLD_LOWER: Final = "governor.decision.escalation.threshold.lower"
    ESCALATION_THRESHOLD_UPPER: Final = "governor.decision.escalation.threshold.upper"


class RunAttr:
    """Generic attribute keys on the run span. A domain adds its own."""

    RESUMED: Final = "governor.resumed"
    TERMINATION_REASON: Final = "governor.termination_reason"
    BACKTRACKS: Final = "governor.backtracks"
    PHASES_VISITED: Final = "governor.phases_visited"
    TOTAL_TOOL_CALLS: Final = "governor.total_tool_calls"
    TOTAL_COST_USD: Final = "governor.total_cost_usd"
    INPUT_TOKENS: Final = "governor.input_tokens"
    OUTPUT_TOKENS: Final = "governor.output_tokens"
    CACHE_READ_TOKENS: Final = "governor.cache_read_tokens"
    CACHE_CREATION_TOKENS: Final = "governor.cache_creation_tokens"
    OUTPUTS_SCREENED: Final = "governor.outputs.screened"
    """G6 (plan 6.5): items of the report and artifacts the output guard screened."""
    OUTPUTS_REDACTED: Final = "governor.outputs.redacted"
    OUTPUTS_WITHHELD: Final = "governor.outputs.withheld"


# ----- Values -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpanTelemetry:
    """What to write to a span: attributes, and an input or output payload."""

    attributes: dict[str, JsonValue] = field(default_factory=dict)
    payload: JsonObject | None = None


class OpenFinding(FrozenModel):
    """A backtrack directive the run has not yet resolved, as the phase span shows it."""

    origin_phase: str = Field(min_length=1)
    hypothesis: str = ""
    required_tools: frozenset[QualifiedTool] = frozenset()


@runtime_checkable
class OutcomeTelemetry(Protocol):
    """A domain's run-span attributes, mapped from its ``domain_outcome``.

    The engine adds them to the run span when the run ends, after
    :func:`run_end_attributes`. Keys are ``governor.*`` names; a domain's
    Phoenix eval definitions read them.
    """

    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]: ...


class NoOutcomeTelemetry:
    """A domain with no run-span attributes of its own."""

    def run_span_attributes(self, domain_outcome: JsonObject) -> Mapping[str, JsonValue]:
        return {}


# ----- Tool spans -----------------------------------------------------------------


def _split(tool: str) -> tuple[str | None, str]:
    target, sep, bare = tool.partition("/")
    return (target, bare) if sep and target and bare else (None, tool)


def tool_span_name(tool: str) -> str:
    """The span name for a call to ``tool``: its bare name (``ds-tools/fit`` is ``fit``)."""
    return _split(tool)[1]


def tool_span_attributes(tool: str, *, phase: str | None = None) -> dict[str, JsonValue]:
    """Attributes a tool span opens with: its target and qualified name, and its phase."""
    target, _ = _split(tool)
    attributes: dict[str, JsonValue] = {TOOL_QUALIFIED_NAME: tool}
    if target is not None:
        attributes[TOOL_TARGET] = target
    if phase is not None:
        attributes[PHASE] = phase
    return attributes


def record_tool_call(span: Span, call: ToolCall, result: ToolResult) -> None:
    """Write one finished tool call to its span, as GOVERNOR's specialist did.

    The arguments are the input and the result's text the output. An error
    result marks the span failed (it is not an exception: the call returned).
    """
    span.set_input(call.arguments)
    span.set_output(result.text)
    span.set_attributes({TOOL_IS_ERROR: result.is_error})
    if result.is_error:
        span.record_error(result.text)


# ----- Phase spans ----------------------------------------------------------------


def phase_span_name(phase: str) -> str:
    return f"phase.{phase}"


def _tool_names(tools: Iterable[QualifiedTool]) -> list[JsonValue]:
    return [str(t) for t in sorted(tools, key=str)]


def _directive_view(directive: BacktrackDirective) -> JsonObject:
    return {
        "hypothesis": directive.hypothesis,
        "rationale": directive.rationale,
        "required_tools": _tool_names(directive.required_tools),
        "forbidden_tools": _tool_names(directive.forbidden_tools),
    }


def phase_start_telemetry(
    lifecycle: LifecycleSchema,
    *,
    phase: str,
    visit: int,
    directive: BacktrackDirective | None = None,
    directive_origin: str | None = None,
    open_findings: Sequence[OpenFinding] = (),
    prior_attempts: int = 0,
    recalled_memories: Sequence[JsonValue] = (),
) -> SpanTelemetry:
    """The phase span's opening attributes and its input.

    ``recalled_memories`` are the items engine priming recalled for the
    visit (plan 4.3), recorded in the input so priming stays inspectable.

    The input is everything a judge needs about the visit's starting
    conditions, because evaluators read one span, not its children. GOVERNOR
    put the same fields there (``Governor._phase_input``).
    """
    transitions: JsonObject = {
        t.on: ("end" if t.target is None else t.target)
        for t in lifecycle.get_phase(phase).transitions
    }
    inbound: JsonObject | None = None
    if directive is not None:
        inbound = {**_directive_view(directive), "origin_phase": directive_origin}
    attributes: dict[str, JsonValue] = {
        PHASE: phase,
        PhaseAttr.VISIT: visit,
        PhaseAttr.HAS_INBOUND_DIRECTIVE: directive is not None,
        PhaseAttr.OPEN_FINDINGS: len(open_findings),
        PhaseAttr.PRIOR_ATTEMPTS: prior_attempts,
        PhaseAttr.RECALLED_MEMORIES: len(recalled_memories),
    }
    payload: JsonObject = {
        "phase": phase,
        "available_transitions": transitions,
        "inbound_directive": inbound,
        "open_findings": [
            {
                "origin_phase": f.origin_phase,
                "hypothesis": f.hypothesis,
                "required_tools": _tool_names(f.required_tools),
            }
            for f in open_findings
        ],
        "prior_attempts": prior_attempts,
    }
    if recalled_memories:
        payload["recalled_memories"] = list(recalled_memories)
    return SpanTelemetry(attributes, payload)


def _transition(lifecycle: LifecycleSchema, phase: str, trigger: str) -> dict[str, JsonValue]:
    """Target and direction of ``trigger`` from ``phase``. Empty if it is not declared."""
    phases = [p.id for p in lifecycle.phases]
    here = lifecycle.get_phase(phase)
    transition = next((t for t in here.transitions if t.on == trigger), None)
    if transition is None:
        return {}
    if transition.target is None:
        return {PhaseAttr.TRANSITION_TARGET: "end", PhaseAttr.TRANSITION_DIRECTION: "terminal"}
    current, target = phases.index(phase), phases.index(transition.target)
    direction = "forward" if target > current else "backward" if target < current else "same"
    return {
        PhaseAttr.TRANSITION_TARGET: transition.target,
        PhaseAttr.TRANSITION_DIRECTION: direction,
    }


def _tool_log(events: Sequence[ToolCalled]) -> list[JsonValue]:
    """The newest calls, compact: clipped arguments and result, and whether it
    errored, as GOVERNOR's phase output had. A result with no text preview
    shows its structured content instead."""
    return [
        {
            "tool": e.tool,
            "args": e.arguments_preview,
            "result": e.result_preview
            or (
                ""
                if e.structured_content is None
                else preview(json.dumps(e.structured_content, sort_keys=True))
            ),
            "error": e.is_error,
        }
        for e in events[-TOOL_LOG_MAX_ENTRIES:]
    ]


def phase_end_telemetry(
    lifecycle: LifecycleSchema,
    context: PhaseEndContext,
    end: PhaseEnd,
    *,
    inbound: BacktrackDirective | None = None,
    role_tools: frozenset[QualifiedTool] = frozenset(),
) -> SpanTelemetry:
    """The phase span's closing attributes and its output, after ``on_phase_end``.

    ``end`` is what :func:`~governor_core.engine_policy.resolve_phase_end`
    returned, so the span shows the transition that happened. ``inbound`` is
    the directive the visit had to honour and ``role_tools`` the tools the
    phase's role grants: the enforced required tools are the directive's
    that the role can call (GOVERNOR's specialist dropped the others), and
    the unmet ones are those with no successful call in the visit.
    """
    outcome = context.outcome
    events = context.tool_events
    transition = _transition(lifecycle, context.phase, end.trigger)
    attributes: dict[str, JsonValue] = {
        **transition,
        PhaseAttr.TRANSITION_TRIGGER: end.trigger,
        PhaseAttr.TRANSITION_OVERRIDDEN: end.overridden,
        PhaseAttr.HAS_OUTBOUND_DIRECTIVE: end.directive is not None,
    }
    if end.overridden:
        attributes[PhaseAttr.SPECIALIST_TRIGGER] = context.trigger
        if end.reason:
            attributes[PhaseAttr.OVERRIDE_REASON] = end.reason
    if end.directive is not None:
        attributes[PhaseAttr.DIRECTIVE_REQUIRED_TOOLS] = _tool_names(end.directive.required_tools)
        attributes[PhaseAttr.DIRECTIVE_FORBIDDEN_TOOLS] = _tool_names(end.directive.forbidden_tools)
    if outcome.exhausted is not None:
        attributes[PhaseAttr.BUDGET_EXHAUSTED] = outcome.exhausted.value
    if outcome.exited_by is not None:
        attributes[PhaseAttr.EXITED_BY] = outcome.exited_by

    errors_by_tool: dict[str, int] = {}
    succeeded: set[str] = set()
    for event in events:
        if event.is_error:
            errors_by_tool[event.tool] = errors_by_tool.get(event.tool, 0) + 1
        else:
            succeeded.add(event.tool)
    enforced = (inbound.required_tools & role_tools) if inbound is not None else frozenset()
    stats = outcome.stats
    usage = outcome.cost.usage
    attributes |= {
        PhaseAttr.TURNS: stats.turns,
        PhaseAttr.TOOL_CALLS: stats.tool_calls,
        PhaseAttr.TOOL_ERRORS: stats.tool_errors,
        PhaseAttr.REPEATED_REFUSALS: sum(1 for n in errors_by_tool.values() if n >= 2),
        PhaseAttr.INVALID_TRIGGER_COUNT: stats.invalid_triggers,
        PhaseAttr.ENFORCED_REQUIRED_TOOLS: _tool_names(enforced),
        PhaseAttr.UNMET_REQUIRED_TOOLS: _tool_names(t for t in enforced if str(t) not in succeeded),
        PhaseAttr.COST_USD: float(outcome.cost.usd),
        PhaseAttr.INPUT_TOKENS: usage.input_tokens,
        PhaseAttr.OUTPUT_TOKENS: usage.output_tokens,
        PhaseAttr.CACHE_READ_TOKENS: usage.cache_read_tokens,
        PhaseAttr.CACHE_CREATION_TOKENS: usage.cache_write_tokens,
    }

    payload: JsonObject = {
        # Always present, so a judge template that reads it binds even when the
        # visit ended without the finish tool (a gate or a budget).
        "reasoning": outcome.summary,
        "transition": {
            "trigger": end.trigger,
            "target": transition.get(PhaseAttr.TRANSITION_TARGET),
            "direction": transition.get(PhaseAttr.TRANSITION_DIRECTION),
        },
        "tool_log": _tool_log(events),
    }
    if end.directive is not None:
        payload["directive"] = _directive_view(end.directive)
    return SpanTelemetry(attributes, payload)


def record_phase_start(span: Span, telemetry: SpanTelemetry) -> None:
    span.set_attributes(telemetry.attributes)
    span.set_input(telemetry.payload)


def record_phase_end(span: Span, telemetry: SpanTelemetry) -> None:
    span.set_attributes(telemetry.attributes)
    span.set_output(telemetry.payload)


# ----- The run span ----------------------------------------------------------------


def run_start_attributes(
    run_id: str, *, model: str | None = None, resumed: bool = False
) -> dict[str, JsonValue]:
    """The run span's opening attributes. A domain may add its inputs."""
    attributes: dict[str, JsonValue] = {RUN_ID: run_id, RunAttr.RESUMED: resumed}
    if model is not None:
        attributes[MODEL] = model
    return attributes


def run_end_attributes(
    *,
    termination_reason: str,
    cost: Cost,
    tool_calls: int,
    phases_visited: Sequence[str],
    backtracks: int,
) -> dict[str, JsonValue]:
    """The run's generic outcome. Raw values only: judging them is the evaluators' job."""
    usage = cost.usage
    return {
        RunAttr.TERMINATION_REASON: termination_reason,
        RunAttr.TOTAL_COST_USD: float(cost.usd),
        RunAttr.TOTAL_TOOL_CALLS: tool_calls,
        RunAttr.PHASES_VISITED: list(phases_visited),
        RunAttr.BACKTRACKS: backtracks,
        RunAttr.INPUT_TOKENS: usage.input_tokens,
        RunAttr.OUTPUT_TOKENS: usage.output_tokens,
        RunAttr.CACHE_READ_TOKENS: usage.cache_read_tokens,
        RunAttr.CACHE_CREATION_TOKENS: usage.cache_write_tokens,
    }
