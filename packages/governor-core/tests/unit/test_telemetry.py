"""The span contract (plan 1.6). Ported from GOVERNOR's ``test_monitoring.py``
(``TestTransitionTelemetry``, ``TestGovernorPhaseSpan``, ``TestWorkflowAttributes``),
over the engine's ``on_phase_end`` result instead of GOVERNOR's ``Governor``."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

from governor_core.budget import BudgetDimension
from governor_core.engine_policy import (
    NullEnginePolicy,
    PhaseEndContext,
    PhaseEndResult,
    resolve_phase_end,
)
from governor_core.engine_tools import DenialLedger, EngineTools
from governor_core.events import PREVIEW_CHARS, Origin, ToolCalled, preview
from governor_core.lifecycle import LifecycleSchema
from governor_core.policy import QualifiedTool
from governor_core.ports.runtime import PhaseOutcome, PhaseStats
from governor_core.ports.tools import StubToolSession
from governor_core.telemetry import (
    MODEL,
    PHASE,
    RUN_ID,
    TOOL_LOG_MAX_ENTRIES,
    TOOL_QUALIFIED_NAME,
    TOOL_TARGET,
    NoOutcomeTelemetry,
    OpenFinding,
    OutcomeTelemetry,
    PhaseAttr,
    RunAttr,
    phase_end_telemetry,
    phase_span_name,
    phase_start_telemetry,
    run_end_attributes,
    run_start_attributes,
    tool_span_attributes,
    tool_span_name,
)
from governor_core.types.cost import Cost, Usage
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonValue

FIT = QualifiedTool.parse("t/fit")
RESAMPLE = QualifiedTool.parse("t/resample")
DROP = QualifiedTool.parse("t/drop")

LIFECYCLE = LifecycleSchema.model_validate(
    {
        "domain": "test",
        "initial_phase": "FE",
        "model_tiers": ["standard"],
        "default_model_tier": "standard",
        "roles": {
            "r.fe": {"tools": ["t/fit", "t/resample"]},
            "r.mod": {"tools": ["t/fit"]},
            "r.ev": {"tools": ["t/fit"]},
        },
        "phases": [
            {
                "id": "FE",
                "role": "r.fe",
                "prompt": "fe.txt",
                "transitions": [{"on": "success", "target": "Modeling"}],
            },
            {
                "id": "Modeling",
                "role": "r.mod",
                "prompt": "m.txt",
                "transitions": [
                    {"on": "success", "target": "Evaluation"},
                    {"on": "below_threshold", "target": "FE"},
                    {"on": "data_issue", "target": "FE"},
                ],
            },
            {
                "id": "Evaluation",
                "role": "r.ev",
                "prompt": "e.txt",
                "transitions": [{"on": "success", "target": None}],
            },
        ],
    }
)


def _event(tool: str, *, error: bool = False, n: int = 0) -> ToolCalled:
    return ToolCalled(
        run_id="r",
        origin=Origin.WORKER,
        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
        phase="Modeling",
        visit=1,
        call_id=f"c{n}",
        tool=tool,
        is_error=error,
        structured_content={"code": "refused"} if error else None,
    )


def _context(
    outcome: PhaseOutcome, trigger: str, events: tuple[ToolCalled, ...] = ()
) -> PhaseEndContext:
    return PhaseEndContext(
        run_id="r",
        phase="Modeling",
        visit=1,
        outcome=outcome,
        trigger=trigger,
        triggers=LIFECYCLE.get_phase("Modeling").triggers,
        tool_events=events,
        history=(),
        tools=EngineTools(StubToolSession({}), DenialLedger()),
    )


def _end_attrs(
    context: PhaseEndContext,
    *,
    inbound: BacktrackDirective | None = None,
    role_tools: frozenset[QualifiedTool] = frozenset(),
) -> dict[str, JsonValue]:
    end = resolve_phase_end(context, PhaseEndResult())
    telemetry = phase_end_telemetry(LIFECYCLE, context, end, inbound=inbound, role_tools=role_tools)
    return telemetry.attributes


# ----- names ----------------------------------------------------------------------


def test_tool_spans_are_named_by_the_bare_tool_with_the_target_as_an_attribute() -> None:
    assert tool_span_name("ds-tools/grid_search") == "grid_search"
    assert tool_span_name("signal_transition") == "signal_transition"
    assert tool_span_attributes("ds-tools/grid_search", phase="Tuning") == {
        TOOL_QUALIFIED_NAME: "ds-tools/grid_search",
        TOOL_TARGET: "ds-tools",
        PHASE: "Tuning",
    }
    assert TOOL_TARGET not in tool_span_attributes("bare")


def test_phase_span_name() -> None:
    assert phase_span_name("Tuning") == "phase.Tuning"


# ----- phase start ------------------------------------------------------------------


def test_phase_input_lists_transitions_and_inbound_directive() -> None:
    directive = BacktrackDirective(
        hypothesis="Title carries signal",
        rationale="Name was dropped",
        required_tools=frozenset({FIT}),
    )
    finding = OpenFinding(
        origin_phase="Modeling", hypothesis="h", required_tools=frozenset({RESAMPLE})
    )
    telemetry = phase_start_telemetry(
        LIFECYCLE,
        phase="Modeling",
        visit=4,
        directive=directive,
        directive_origin="Evaluation",
        open_findings=[finding],
        prior_attempts=2,
    )
    assert telemetry.payload == {
        "phase": "Modeling",
        "available_transitions": {
            "success": "Evaluation",
            "below_threshold": "FE",
            "data_issue": "FE",
        },
        "inbound_directive": {
            "hypothesis": "Title carries signal",
            "rationale": "Name was dropped",
            "required_tools": ["t/fit"],
            "forbidden_tools": [],
            "origin_phase": "Evaluation",
        },
        "open_findings": [
            {"origin_phase": "Modeling", "hypothesis": "h", "required_tools": ["t/resample"]}
        ],
        "prior_attempts": 2,
    }
    assert telemetry.attributes == {
        PHASE: "Modeling",
        PhaseAttr.VISIT: 4,
        PhaseAttr.HAS_INBOUND_DIRECTIVE: True,
        PhaseAttr.OPEN_FINDINGS: 1,
        PhaseAttr.PRIOR_ATTEMPTS: 2,
        PhaseAttr.RECALLED_MEMORIES: 0,
    }


def test_phase_input_has_no_directive_when_none_inbound() -> None:
    telemetry = phase_start_telemetry(LIFECYCLE, phase="FE", visit=0)
    assert telemetry.payload is not None
    assert telemetry.payload["inbound_directive"] is None
    assert telemetry.payload["open_findings"] == []
    assert telemetry.attributes[PhaseAttr.HAS_INBOUND_DIRECTIVE] is False


# ----- phase end ---------------------------------------------------------------------


def test_forward_transition_with_counters_and_cost() -> None:
    outcome = PhaseOutcome(
        trigger="success",
        summary="scores ok",
        stats=PhaseStats(turns=3, tool_calls=2, tool_errors=0, invalid_triggers=1),
        cost=Cost(
            usd=Decimal("0.25"),
            usage=Usage(
                input_tokens=10, output_tokens=5, cache_read_tokens=40, cache_write_tokens=2
            ),
        ),
    )
    attrs = _end_attrs(_context(outcome, "success", (_event("t/fit"),)))
    assert attrs[PhaseAttr.TRANSITION_TRIGGER] == "success"
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "Evaluation"
    assert attrs[PhaseAttr.TRANSITION_DIRECTION] == "forward"
    assert attrs[PhaseAttr.TRANSITION_OVERRIDDEN] is False
    assert PhaseAttr.SPECIALIST_TRIGGER not in attrs
    assert attrs[PhaseAttr.HAS_OUTBOUND_DIRECTIVE] is False
    assert PhaseAttr.DIRECTIVE_REQUIRED_TOOLS not in attrs
    assert attrs[PhaseAttr.TOOL_CALLS] == 2
    assert attrs[PhaseAttr.TURNS] == 3
    assert attrs[PhaseAttr.TOOL_ERRORS] == 0
    assert attrs[PhaseAttr.REPEATED_REFUSALS] == 0
    assert attrs[PhaseAttr.INVALID_TRIGGER_COUNT] == 1
    assert attrs[PhaseAttr.ENFORCED_REQUIRED_TOOLS] == []
    assert attrs[PhaseAttr.UNMET_REQUIRED_TOOLS] == []
    assert attrs[PhaseAttr.COST_USD] == 0.25
    assert attrs[PhaseAttr.INPUT_TOKENS] == 10
    assert attrs[PhaseAttr.CACHE_READ_TOKENS] == 40
    assert attrs[PhaseAttr.CACHE_CREATION_TOKENS] == 2


def test_backtrack_carries_the_directive_but_free_text_stays_out_of_attributes() -> None:
    directive = BacktrackDirective(
        hypothesis="too few minority rows",
        rationale="recall is poor",
        required_tools=frozenset({RESAMPLE}),
        forbidden_tools=frozenset({DROP}),
    )
    outcome = PhaseOutcome(trigger="below_threshold", directive=directive, summary="stuck")
    context = _context(outcome, "below_threshold")
    end = resolve_phase_end(context, PhaseEndResult())
    telemetry = phase_end_telemetry(LIFECYCLE, context, end)
    attrs = telemetry.attributes
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "FE"
    assert attrs[PhaseAttr.TRANSITION_DIRECTION] == "backward"
    assert attrs[PhaseAttr.HAS_OUTBOUND_DIRECTIVE] is True
    assert attrs[PhaseAttr.DIRECTIVE_REQUIRED_TOOLS] == ["t/resample"]
    assert attrs[PhaseAttr.DIRECTIVE_FORBIDDEN_TOOLS] == ["t/drop"]
    assert not any("hypothesis" in k or "rationale" in k for k in attrs)
    assert telemetry.payload is not None
    assert telemetry.payload["reasoning"] == "stuck"
    assert telemetry.payload["directive"] == {
        "hypothesis": "too few minority rows",
        "rationale": "recall is poor",
        "required_tools": ["t/resample"],
        "forbidden_tools": ["t/drop"],
    }
    assert telemetry.payload["transition"] == {
        "trigger": "below_threshold",
        "target": "FE",
        "direction": "backward",
    }


def test_terminal_transition() -> None:
    context = PhaseEndContext(
        run_id="r",
        phase="Evaluation",
        visit=2,
        outcome=PhaseOutcome(trigger="success"),
        trigger="success",
        triggers=("success",),
        tool_events=(),
        history=(),
        tools=EngineTools(StubToolSession({}), DenialLedger()),
    )
    attrs = _end_attrs(context)
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "end"
    assert attrs[PhaseAttr.TRANSITION_DIRECTION] == "terminal"


def test_span_follows_the_trigger_on_phase_end_settled_on() -> None:
    """GOVERNOR's ``test_span_follows_the_trigger_the_engine_settled_on``, through
    the engine policy's override instead of ``Governor.finish_phase``."""
    synthetic = BacktrackDirective(hypothesis="N/A metric", required_tools=frozenset({RESAMPLE}))
    context = _context(PhaseOutcome(trigger="success", summary="done"), "success")
    result = PhaseEndResult(trigger="data_issue", directive=synthetic, reason="metric missing")
    end = resolve_phase_end(context, result)
    telemetry = phase_end_telemetry(LIFECYCLE, context, end)
    attrs = telemetry.attributes
    assert attrs[PhaseAttr.TRANSITION_TRIGGER] == "data_issue"
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "FE"
    assert attrs[PhaseAttr.TRANSITION_DIRECTION] == "backward"
    assert attrs[PhaseAttr.TRANSITION_OVERRIDDEN] is True
    assert attrs[PhaseAttr.SPECIALIST_TRIGGER] == "success"
    assert attrs[PhaseAttr.OVERRIDE_REASON] == "metric missing"
    assert attrs[PhaseAttr.HAS_OUTBOUND_DIRECTIVE] is True
    assert telemetry.payload is not None
    assert telemetry.payload["transition"] == {
        "trigger": "data_issue",
        "target": "FE",
        "direction": "backward",
    }
    assert telemetry.payload["directive"] == {
        "hypothesis": "N/A metric",
        "rationale": "",
        "required_tools": ["t/resample"],
        "forbidden_tools": [],
    }


def test_unchanged_exit_leaves_the_span_as_signalled() -> None:
    context = _context(PhaseOutcome(trigger="success"), "success")
    policy = NullEnginePolicy()
    end = resolve_phase_end(context, asyncio.run(policy.on_phase_end(context)))
    attrs = phase_end_telemetry(LIFECYCLE, context, end).attributes
    assert attrs[PhaseAttr.TRANSITION_OVERRIDDEN] is False
    assert PhaseAttr.SPECIALIST_TRIGGER not in attrs


def test_budget_exhaustion_and_forced_exit_are_recorded() -> None:
    context = _context(PhaseOutcome(exhausted=BudgetDimension.TOOL_CALLS), "below_threshold")
    attrs = _end_attrs(context)
    assert attrs[PhaseAttr.BUDGET_EXHAUSTED] == "tool_calls"
    assert attrs[PhaseAttr.TRANSITION_TRIGGER] == "below_threshold"
    gated = _context(PhaseOutcome(trigger="data_issue", exited_by="silence"), "data_issue")
    assert _end_attrs(gated)[PhaseAttr.EXITED_BY] == "silence"


def test_repeated_errors_are_counted_per_tool() -> None:
    events = (
        _event("t/fit", error=True, n=1),
        _event("t/fit", error=True, n=2),
        _event("t/resample", error=True, n=3),
    )
    outcome = PhaseOutcome(trigger="success", stats=PhaseStats(tool_calls=3, tool_errors=3))
    attrs = _end_attrs(_context(outcome, "success", events))
    assert attrs[PhaseAttr.TOOL_ERRORS] == 3
    assert attrs[PhaseAttr.REPEATED_REFUSALS] == 1


def test_only_the_required_tools_the_role_grants_are_enforced() -> None:
    inbound = BacktrackDirective(required_tools=frozenset({FIT, RESAMPLE}))
    context = _context(PhaseOutcome(trigger="success"), "success", (_event("t/fit"),))
    attrs = _end_attrs(context, inbound=inbound, role_tools=frozenset({FIT}))
    assert attrs[PhaseAttr.ENFORCED_REQUIRED_TOOLS] == ["t/fit"]
    assert attrs[PhaseAttr.UNMET_REQUIRED_TOOLS] == []


def test_a_required_tool_that_only_errored_stays_unmet() -> None:
    inbound = BacktrackDirective(required_tools=frozenset({FIT}))
    events = (_event("t/fit", error=True),)
    context = _context(PhaseOutcome(trigger="success"), "success", events)
    attrs = _end_attrs(context, inbound=inbound, role_tools=frozenset({FIT}))
    assert attrs[PhaseAttr.UNMET_REQUIRED_TOOLS] == ["t/fit"]


def test_tool_log_flags_errors_clips_results_and_keeps_the_newest() -> None:
    big = ToolCalled.model_validate(
        {**_event("t/fit").model_dump(), "structured_content": {"x": "y" * 1000}}
    )
    events = (*(_event("t/fit", n=i) for i in range(TOOL_LOG_MAX_ENTRIES)), big)
    events = (_event("t/resample", error=True), *events)
    context = _context(PhaseOutcome(trigger="success"), "success", events)
    telemetry = phase_end_telemetry(
        LIFECYCLE, context, resolve_phase_end(context, PhaseEndResult())
    )
    assert telemetry.payload is not None
    log = telemetry.payload["tool_log"]
    assert isinstance(log, list)
    assert len(log) == TOOL_LOG_MAX_ENTRIES
    assert all(isinstance(e, dict) and e["tool"] == "t/fit" for e in log)
    last = log[-1]
    assert isinstance(last, dict) and isinstance(last["result"], str)
    assert len(last["result"]) < 400
    assert telemetry.payload["reasoning"] == ""


def test_tool_called_clips_long_previews() -> None:
    event = ToolCalled.model_validate(
        {**_event("t/fit").model_dump(), "result_preview": "x" * 1000}
    )
    assert event.result_preview == preview("x" * 1000)
    assert len(event.result_preview) == PREVIEW_CHARS + 3
    again = ToolCalled.model_validate(event.model_dump())
    assert again.result_preview == event.result_preview


def test_tool_log_entries_carry_the_events_previews() -> None:
    event = ToolCalled.model_validate(
        {
            **_event("t/fit", error=True).model_dump(),
            "arguments_preview": preview('{"target_col": "y"}'),
            "result_preview": preview("Error: " + "x" * 1000),
        }
    )
    context = _context(PhaseOutcome(trigger="success"), "success", (event,))
    telemetry = phase_end_telemetry(
        LIFECYCLE, context, resolve_phase_end(context, PhaseEndResult())
    )
    assert telemetry.payload is not None
    log = telemetry.payload["tool_log"]
    assert isinstance(log, list)
    (entry,) = log
    assert isinstance(entry, dict)
    assert entry["args"] == '{"target_col": "y"}'
    assert entry["error"] is True
    assert isinstance(entry["result"], str) and entry["result"].endswith("...")
    assert len(entry["result"]) == PREVIEW_CHARS + 3
    assert "directive" not in telemetry.payload


# ----- the run span ------------------------------------------------------------------


def test_run_attributes() -> None:
    assert run_start_attributes("run-1", model="m", resumed=True) == {
        RUN_ID: "run-1",
        RunAttr.RESUMED: True,
        MODEL: "m",
    }
    attrs = run_end_attributes(
        termination_reason="plateau_ceiling",
        cost=Cost(usd=Decimal("1.5"), usage=Usage(input_tokens=100, cache_read_tokens=40)),
        tool_calls=12,
        phases_visited=["EDA", "Modeling"],
        backtracks=2,
    )
    assert attrs[RunAttr.TERMINATION_REASON] == "plateau_ceiling"
    assert attrs[RunAttr.TOTAL_COST_USD] == 1.5
    assert attrs[RunAttr.PHASES_VISITED] == ["EDA", "Modeling"]
    assert attrs[RunAttr.BACKTRACKS] == 2
    assert attrs[RunAttr.CACHE_READ_TOKENS] == 40


def test_no_outcome_telemetry() -> None:
    telemetry = NoOutcomeTelemetry()
    assert isinstance(telemetry, OutcomeTelemetry)
    assert telemetry.run_span_attributes({"x": 1}) == {}
