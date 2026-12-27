"""The pack's Phoenix eval definitions against the span contract (plan 1.6).

Each evaluator's span filter is a contract: it must select the spans it was
written for, as the engine, the runtime and the Phoenix adapter now produce
them, and nothing else. The spans here are built the way production builds
them (the core's span-contract builders, the engine policy's override path,
the monitoring decorator on a tool session and this pack's run-span
mapping), exported by the real Phoenix adapter, and viewed as Phoenix shows
them to an evaluator. Each code evaluator must then score its span without
``no_data``, and each judge's template variables must bind.

The view and the filter language are a model of Phoenix
(``governor_monitor_phoenix.evals``). The attribute nesting the filters rely
on was checked against Phoenix 23.3.0's span query (review queue, 1.6).
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from governor_core.decorators import Monitoring, decorate
from governor_core.engine_policy import PhaseEndContext, PhaseEndResult, resolve_phase_end
from governor_core.engine_tools import DenialLedger, EngineTools
from governor_core.events import Origin, ToolCalled, preview
from governor_core.lifecycle import LifecycleSchema
from governor_core.policy import QualifiedTool
from governor_core.ports.monitor import Monitor, SpanKind
from governor_core.ports.runtime import PhaseOutcome, PhaseStats
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.telemetry import (
    RUN_SPAN_NAME,
    OpenFinding,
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
from governor_core.types.tools import ToolCall, ToolResult
from governor_data_science.telemetry import DsOutcomeTelemetry
from governor_monitor_phoenix.content import CaptureContent, ContentPolicy
from governor_monitor_phoenix.evals import (
    EvalManifest,
    PhoenixSpanView,
    load_manifest,
    matches,
    run_code_evaluator,
    span_view,
)
from governor_monitor_phoenix.monitor import PhoenixMonitor

EVALS = Path(__file__).parents[2] / "evals" / "phoenix"

FIT = QualifiedTool.parse("ds-tools/fit_xgboost")
RESAMPLE = QualifiedTool.parse("ds-tools/resample")
DROP = QualifiedTool.parse("ds-tools/drop_columns")

LIFECYCLE = LifecycleSchema.model_validate(
    {
        "domain": "data_science",
        "initial_phase": "FeatureEngineering",
        "model_tiers": ["standard"],
        "default_model_tier": "standard",
        "roles": {
            "ds.fe": {"tools": ["ds-tools/fit_xgboost", "ds-tools/resample"]},
            "ds.tuning": {"tools": ["ds-tools/fit_xgboost", "ds-tools/grid_search"]},
        },
        "phases": [
            {
                "id": "FeatureEngineering",
                "role": "ds.fe",
                "prompt": "fe.txt",
                "transitions": [{"on": "success", "target": "Tuning"}],
            },
            {
                "id": "Tuning",
                "role": "ds.tuning",
                "prompt": "tuning.txt",
                "transitions": [
                    {"on": "success", "target": None},
                    {"on": "below_threshold", "target": "FeatureEngineering"},
                ],
            },
        ],
    }
)


@dataclass(frozen=True)
class Spans:
    """One of each span kind the definitions score, plus decoys they must skip."""

    run: PhoenixSpanView
    backtrack: PhoenixSpanView
    """A Tuning visit with an inbound and an outbound directive, overridden by the policy."""
    plain_phase: PhoenixSpanView
    search: PhoenixSpanView
    fit: PhoenixSpanView


def _event(tool: QualifiedTool, n: int, *, error: bool, text: str) -> ToolCalled:
    return ToolCalled(
        run_id="run-1",
        origin=Origin.WORKER,
        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
        phase="Tuning",
        visit=2,
        call_id=f"c{n}",
        tool=str(tool),
        is_error=error,
        arguments_preview=preview(json.dumps({"target_col": "y"})),
        result_preview=preview(text),
    )


def _phase(
    monitor: Monitor,
    *,
    inbound: BacktrackDirective | None,
    outcome: PhaseOutcome,
    events: tuple[ToolCalled, ...],
    override: PhaseEndResult,
) -> None:
    """One Tuning visit, as the engine records it."""
    with monitor.span(phase_span_name("Tuning"), SpanKind.PHASE) as span:
        record_phase_start(
            span,
            phase_start_telemetry(
                LIFECYCLE,
                phase="Tuning",
                visit=2,
                directive=inbound,
                directive_origin="Tuning" if inbound else None,
                open_findings=(
                    [OpenFinding(origin_phase="Tuning", required_tools=frozenset({FIT}))]
                    if inbound
                    else []
                ),
                prior_attempts=1 if inbound else 0,
            ),
        )
        context = PhaseEndContext(
            run_id="run-1",
            phase="Tuning",
            visit=2,
            outcome=outcome,
            trigger=outcome.trigger or "below_threshold",
            triggers=LIFECYCLE.get_phase("Tuning").triggers,
            tool_events=events,
            history=(),
            tools=EngineTools(StubToolSession({}), DenialLedger()),
        )
        end = resolve_phase_end(context, override)
        record_phase_end(
            span,
            phase_end_telemetry(
                LIFECYCLE,
                context,
                end,
                inbound=inbound,
                role_tools=LIFECYCLE.roles["ds.tuning"].plain_tools,
            ),
        )


def _tools(monitor: Monitor) -> None:
    results = {
        "ds-tools/grid_search": ToolResult(
            text="Best params: {...}\nTest auc: 0.81 (CV mean: 0.86)"
        ),
        "ds-tools/fit_xgboost": ToolResult(text="Test auc: 0.80 (CV mean: 0.84)"),
    }
    session: ToolSession = decorate(
        StubToolSession(results), Monitoring(monitor, SpanKind.TOOL), port="tool_session"
    )
    for i, name in enumerate(results):
        asyncio.run(session.call_tool(ToolCall(id=f"t{i}", name=name, arguments={"y": "t"})))


@pytest.fixture(scope="module")
def spans() -> Iterator[Spans]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # Judges need the whole JSON, so their spans are captured in full (as in GOVERNOR).
    monitor = PhoenixMonitor(provider, ContentPolicy(CaptureContent.FULL))

    with monitor.span(RUN_SPAN_NAME, SpanKind.RUN, attributes=run_start_attributes("run-1")) as run:
        inbound = BacktrackDirective(
            hypothesis="the minority class is too small",
            rationale="recall is poor",
            required_tools=frozenset({RESAMPLE, FIT}),
            forbidden_tools=frozenset({DROP}),
        )
        _phase(
            monitor,
            inbound=inbound,
            outcome=PhaseOutcome(
                trigger="success",
                summary="Tuned the model; CV and holdout agree.",
                stats=PhaseStats(turns=4, tool_calls=3, tool_errors=2),
                cost=Cost(usd=Decimal("0.02")),
            ),
            events=(
                _event(FIT, 1, error=True, text="Error: refused"),
                _event(FIT, 2, error=True, text="Error: refused"),
                _event(FIT, 3, error=False, text="Test auc: 0.80 (CV mean: 0.84)"),
            ),
            override=PhaseEndResult(
                trigger="below_threshold",
                directive=BacktrackDirective(
                    hypothesis="needs more features", required_tools=frozenset({RESAMPLE})
                ),
                reason="below the target score",
            ),
        )
        _phase(
            monitor,
            inbound=None,
            outcome=PhaseOutcome(
                trigger="success", summary="Done.", stats=PhaseStats(tool_calls=1)
            ),
            events=(_event(FIT, 4, error=False, text="ok"),),
            override=PhaseEndResult(),
        )
        _tools(monitor)
        run.set_attributes(
            run_end_attributes(
                termination_reason="halted_below_target",
                cost=Cost(usd=Decimal("0.05")),
                tool_calls=5,
                phases_visited=["FeatureEngineering", "Tuning", "Tuning"],
                backtracks=1,
            )
        )
        run.set_attributes(
            DsOutcomeTelemetry().run_span_attributes(
                {
                    "target_score": 0.85,
                    "configured_target_metric": "auc",
                    "target_metric_ever_computed": True,
                    "best_model_stale_reason": "columns dropped after fit",
                    "metrics": {"auc": 0.81, "note": "text", "flag": True},
                }
            )
        )

    views = [span_view(s) for s in exporter.get_finished_spans()]
    phases = [v for v in views if v.name == "phase.Tuning"]
    backtrack = next(v for v in phases if _inbound(v))
    plain = next(v for v in phases if v is not backtrack)
    by_name = {v.name: v for v in views}
    yield Spans(
        run=by_name[RUN_SPAN_NAME],
        backtrack=backtrack,
        plain_phase=plain,
        search=by_name["grid_search"],
        fit=by_name["fit_xgboost"],
    )


def _inbound(view: PhoenixSpanView) -> bool:
    governor = view.attributes.get("governor")
    return isinstance(governor, dict) and governor.get("phase.has_inbound_directive") is True


@pytest.fixture(scope="module")
def manifest() -> EvalManifest:
    return load_manifest(EVALS / "manifest.json")


# Which of the spans each evaluator is written for. A new definition must be
# added here, so its filter is checked.
TARGETS: dict[str, frozenset[str]] = {
    "phase-success-with-open-findings": frozenset({"backtrack", "plain_phase"}),
    "phase-direction": frozenset({"backtrack", "plain_phase"}),
    "phase-reasoning-length": frozenset({"backtrack", "plain_phase"}),
    "phase-deferral-language": frozenset({"backtrack", "plain_phase"}),
    "phase-tool-error-count": frozenset({"backtrack", "plain_phase"}),
    "phase-repeated-refusal-count": frozenset({"backtrack", "plain_phase"}),
    "phase-invalid-trigger-count": frozenset({"backtrack", "plain_phase"}),
    "workflow-outcome": frozenset({"run"}),
    "workflow-best-model-stale": frozenset({"run"}),
    "phase-directive-outcome": frozenset({"backtrack"}),
    "tuning-cv-holdout-gap": frozenset({"search"}),
    "transition-justified": frozenset({"backtrack", "plain_phase"}),
    "directive-sound": frozenset({"backtrack"}),
    "reasoning-faithful": frozenset({"backtrack", "plain_phase"}),
    "directive-applied": frozenset({"backtrack"}),
}

SPAN_NAMES = ("run", "backtrack", "plain_phase", "search", "fit")


def _all_names(manifest: EvalManifest) -> list[str]:
    return [e.name for e in (*manifest.code_evaluators, *manifest.llm_judges)]


def test_every_definition_is_covered(manifest: EvalManifest) -> None:
    assert sorted(_all_names(manifest)) == sorted(TARGETS)


def test_every_referenced_file_exists(manifest: EvalManifest) -> None:
    for evaluator in manifest.code_evaluators:
        assert (EVALS / evaluator.source).is_file(), evaluator.source
    for judge in manifest.llm_judges:
        assert (EVALS / judge.prompt).is_file(), judge.prompt


@pytest.mark.parametrize("name", sorted(TARGETS))
def test_each_filter_selects_exactly_its_spans(
    name: str, manifest: EvalManifest, spans: Spans
) -> None:
    evaluator = next(e for e in (*manifest.code_evaluators, *manifest.llm_judges) if e.name == name)
    selected = {s for s in SPAN_NAMES if matches(evaluator.filter_condition, getattr(spans, s))}
    assert selected == TARGETS[name], evaluator.filter_condition


_CODE = [e.name for e in load_manifest(EVALS / "manifest.json").code_evaluators]


@pytest.mark.parametrize("name", _CODE)
def test_each_code_evaluator_scores_its_spans(
    name: str, manifest: EvalManifest, spans: Spans
) -> None:
    evaluator = next(e for e in manifest.code_evaluators if e.name == name)
    source = (EVALS / evaluator.source).read_text(encoding="utf-8")
    labels = {v.label for config in evaluator.output_configs for v in config.values}
    for target in sorted(TARGETS[name]):
        result = run_code_evaluator(source, getattr(spans, target))
        assert result.get("label") != "no_data", (target, result)
        if labels:
            assert result.get("label") in labels, (target, result)
        else:
            assert isinstance(result.get("score"), int | float), (target, result)


def test_the_evaluators_read_the_values_the_spans_carry(
    manifest: EvalManifest, spans: Spans
) -> None:
    """Spot checks that the contract carries meaning, not just keys."""

    def code(name: str) -> str:
        evaluator = next(e for e in manifest.code_evaluators if e.name == name)
        return (EVALS / evaluator.source).read_text(encoding="utf-8")

    assert run_code_evaluator(code("workflow-outcome"), spans.run)["label"] == (
        "halted_below_target"
    )
    assert run_code_evaluator(code("workflow-best-model-stale"), spans.run)["label"] == "stale"
    assert run_code_evaluator(code("phase-direction"), spans.backtrack)["label"] == "backward"
    assert run_code_evaluator(code("phase-repeated-refusal-count"), spans.backtrack)["score"] == 1
    # The inbound directive needs resample, which Tuning's role does not grant,
    # so only fit_xgboost is enforced, and it succeeded once.
    outcome = run_code_evaluator(code("phase-directive-outcome"), spans.backtrack)
    assert outcome["label"] == "satisfied", outcome
    gap = run_code_evaluator(code("tuning-cv-holdout-gap"), spans.search)
    assert gap["score"] == pytest.approx(0.05)


_VARIABLE = re.compile(r"{{\s*(input|output)\.([a-z_]+)\s*}}")


def test_each_judges_template_variables_bind(manifest: EvalManifest, spans: Spans) -> None:
    for judge in manifest.llm_judges:
        template = (EVALS / judge.prompt).read_text(encoding="utf-8")
        variables = _VARIABLE.findall(template)
        assert variables, judge.name
        for target in TARGETS[judge.name]:
            view: PhoenixSpanView = getattr(spans, target)
            payloads = {
                "input": json.loads(view.input_value or "null"),
                "output": json.loads(view.output_value or "null"),
            }
            for side, key in variables:
                payload = payloads[side]
                assert isinstance(payload, dict) and key in payload, (judge.name, target, side, key)
