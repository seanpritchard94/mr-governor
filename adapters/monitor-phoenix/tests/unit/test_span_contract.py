"""The span contract through the Phoenix adapter, from the engine's hooks to the exported span.

GOVERNOR's ``test_monitoring.py`` pinned the phase span through its
``Governor``. Here the same assertions run through what the engine does
(plan 1.6): open the phase span, let the domain's ``on_phase_end`` override
the exit (through ``run_policy_hook``, as the engine runs every hook),
resolve it, write the end telemetry, then close the span. They also check
the registry finds the adapter through its entry point.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from governor_core.engine_policy import (
    NullEnginePolicy,
    PhaseEndContext,
    PhaseEndResult,
    resolve_phase_end,
)
from governor_core.engine_tools import DenialLedger, EngineTools, run_policy_hook
from governor_core.lifecycle import LifecycleSchema
from governor_core.policy import QualifiedTool
from governor_core.ports.monitor import MONITOR_PORT, Monitor, NoopMonitor, SpanKind
from governor_core.ports.runtime import PhaseOutcome, PhaseStats
from governor_core.ports.tools import StubToolSession
from governor_core.registry import Registry
from governor_core.telemetry import (
    RUN_SPAN_NAME,
    PhaseAttr,
    RunAttr,
    phase_end_telemetry,
    phase_span_name,
    phase_start_telemetry,
    record_phase_end,
    record_phase_start,
    run_end_attributes,
    run_start_attributes,
)
from governor_core.types.cost import Cost
from governor_core.types.directives import BacktrackDirective
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.monitor import PhoenixMonitor

RESAMPLE = QualifiedTool.parse("ds-tools/resample")

LIFECYCLE = LifecycleSchema.model_validate(
    {
        "domain": "test",
        "initial_phase": "FeatureEngineering",
        "model_tiers": ["standard"],
        "default_model_tier": "standard",
        "roles": {
            "r.fe": {"tools": ["ds-tools/fit_xgboost", "ds-tools/resample"]},
            "r.mod": {"tools": ["ds-tools/fit_xgboost"]},
        },
        "phases": [
            {
                "id": "FeatureEngineering",
                "role": "r.fe",
                "prompt": "fe.txt",
                "transitions": [{"on": "success", "target": "Modeling"}],
            },
            {
                "id": "Modeling",
                "role": "r.mod",
                "prompt": "m.txt",
                "transitions": [
                    {"on": "success", "target": None},
                    {"on": "data_issue", "target": "FeatureEngineering"},
                ],
            },
        ],
    }
)


class _EarlyBacktrack(NullEnginePolicy):
    """Rewrites success to data_issue, as GOVERNOR's early-backtrack guard did."""

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        return PhaseEndResult(
            trigger="data_issue",
            directive=BacktrackDirective(
                hypothesis="N/A metric", required_tools=frozenset({RESAMPLE})
            ),
            reason="target metric never computed",
        )


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def monitor(exporter: InMemorySpanExporter) -> PhoenixMonitor:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return PhoenixMonitor(provider, ContentPolicy(CaptureContent.FULL))


def _attrs(span: ReadableSpan) -> dict[str, Any]:
    # Any: OpenTelemetry attribute values.
    return dict(span.attributes or {})


async def _visit(monitor: Monitor, policy: NullEnginePolicy, outcome: PhaseOutcome) -> None:
    """One visit as the engine runs it, without the worker."""
    ledger = DenialLedger()
    tools = EngineTools(StubToolSession({}), ledger)
    with monitor.span(phase_span_name("Modeling"), SpanKind.PHASE) as span:
        record_phase_start(span, phase_start_telemetry(LIFECYCLE, phase="Modeling", visit=1))
        context = PhaseEndContext(
            run_id="run-1",
            phase="Modeling",
            visit=1,
            outcome=outcome,
            trigger=outcome.trigger or "data_issue",
            triggers=LIFECYCLE.get_phase("Modeling").triggers,
            tool_events=(),
            history=(),
            tools=tools,
        )
        result = await run_policy_hook(ledger, "on_phase_end", lambda: policy.on_phase_end(context))
        end = resolve_phase_end(context, result)
        record_phase_end(span, phase_end_telemetry(LIFECYCLE, context, end))


def test_an_override_from_on_phase_end_lands_on_the_exported_span(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    outcome = PhaseOutcome(trigger="success", summary="done", stats=PhaseStats(tool_calls=2))
    asyncio.run(_visit(monitor, _EarlyBacktrack(), outcome))
    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert span.name == "phase.Modeling"
    assert attrs["openinference.span.kind"] == "AGENT"
    assert attrs[PhaseAttr.TRANSITION_TRIGGER] == "data_issue"
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "FeatureEngineering"
    assert attrs[PhaseAttr.TRANSITION_DIRECTION] == "backward"
    assert attrs[PhaseAttr.TRANSITION_OVERRIDDEN] is True
    assert attrs[PhaseAttr.SPECIALIST_TRIGGER] == "success"
    assert attrs[PhaseAttr.HAS_OUTBOUND_DIRECTIVE] is True
    assert list(attrs[PhaseAttr.DIRECTIVE_REQUIRED_TOOLS]) == ["ds-tools/resample"]
    assert attrs[PhaseAttr.TOOL_CALLS] == 2
    assert '"trigger": "data_issue"' in attrs["output.value"]
    assert '"available_transitions"' in attrs["input.value"]


def test_an_unchanged_exit_is_not_marked_overridden(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    asyncio.run(_visit(monitor, NullEnginePolicy(), PhaseOutcome(trigger="success")))
    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert attrs[PhaseAttr.TRANSITION_OVERRIDDEN] is False
    assert PhaseAttr.SPECIALIST_TRIGGER not in attrs
    assert attrs[PhaseAttr.TRANSITION_TARGET] == "end"


def test_the_run_span_keeps_governors_name_and_outcome_attributes(
    monitor: PhoenixMonitor, exporter: InMemorySpanExporter
) -> None:
    with monitor.span(RUN_SPAN_NAME, SpanKind.RUN, attributes=run_start_attributes("run-1")) as s:
        s.set_attributes(
            run_end_attributes(
                termination_reason="terminal_success",
                cost=Cost(),
                tool_calls=3,
                phases_visited=["FeatureEngineering", "Modeling"],
                backtracks=0,
            )
        )
    (span,) = exporter.get_finished_spans()
    attrs = _attrs(span)
    assert span.name == "governor.workflow"
    assert attrs["openinference.span.kind"] == "CHAIN"
    assert attrs["session.id"] == "run-1"
    assert attrs[RunAttr.TERMINATION_REASON] == "terminal_success"
    assert list(attrs[RunAttr.PHASES_VISITED]) == ["FeatureEngineering", "Modeling"]


def test_the_registry_finds_the_adapter_through_its_entry_point() -> None:
    registry = Registry(MONITOR_PORT)
    assert "phoenix" in registry.names()
    resolution = registry.resolve("phoenix", {"endpoint": "http://127.0.0.1:9/v1/traces"})
    assert isinstance(resolution.instance, PhoenixMonitor)
    resolution.instance.shutdown()


def test_a_failed_start_falls_back_to_the_null_monitor() -> None:
    resolution = Registry(MONITOR_PORT).resolve("phoenix", {"ca_file": "/nonexistent/ca.pem"})
    assert isinstance(resolution.instance, NoopMonitor)
