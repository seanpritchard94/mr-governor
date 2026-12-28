"""The research domain's Phoenix eval definitions against the span contract (plan 8.3).

As for the data-science pack (``domains/data-science/tests/contract``): each
evaluator's span filter must select the spans it was written for, as the
runtime, the Phoenix adapter and this pack's run-span mapping produce them,
and nothing else. The tool spans' text comes from a real ``library`` server
(its ``check_answer`` and ``write_answer`` results), passed through the
monitoring decorator on a tool session and exported by the real Phoenix
adapter. Each code evaluator must then score its spans, and the judge's
template variables must bind.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import mcp_types as types
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from governor_core.decorators import Monitoring, decorate
from governor_core.ports.monitor import SpanKind
from governor_core.ports.tools import StubToolSession, ToolSession
from governor_core.telemetry import RUN_SPAN_NAME, run_end_attributes, run_start_attributes
from governor_core.types.cost import Cost
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult
from governor_example.config import ResearchOptions
from governor_example.corpus import Corpus, KeyPoint
from governor_example.library import build_library
from governor_example.telemetry import ExampleOutcomeTelemetry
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
RESEARCH = Path(__file__).resolve().parents[4] / "infra/compose/datasets/research"
BASE = "https://corpus-web:8443"
MINUTES = f"{BASE}/harbour-town/council-minutes-2019-03.md"
NITRATE = "the aquifer contamination comes mainly from fertiliser runoff"
CLAIMS: list[JsonObject] = [
    {"text": "Fertiliser runoff contaminated the aquifer.", "evidence_ids": ["e1"]}
]


def _library_texts() -> dict[str, str]:
    """The real library's ``write_answer`` and ``check_answer`` result text."""
    options = ResearchOptions(
        corpus="harbour-town",
        question="Why did the source change?",
        key_points=(
            KeyPoint(id="kp1", phrasings=("runoff",), sources=("council-minutes-2019-03",)),
            KeyPoint(id="kp2", phrasings=("4.2 million",), sources=("budget-2019",)),
        ),
    )
    kit = build_library(options, Corpus.load(RESEARCH, "harbour-town", BASE))

    def text(result: types.CallToolResult) -> str:
        assert not result.is_error
        return " ".join(c.text for c in result.content if isinstance(c, types.TextContent))

    async def body() -> dict[str, str]:
        await kit.call("open_visit", {"visit": 0, "sub": "run-1/phase-0"})
        await kit.call("save_evidence", {"url": MINUTES, "quote": NITRATE})
        return {
            "library/write_answer": text(await kit.call("write_answer", {"claims": CLAIMS})),
            "library/check_answer": text(await kit.call("check_answer", {})),
            "library/list_evidence": text(await kit.call("list_evidence", {})),
        }

    return asyncio.run(body())


@dataclass(frozen=True)
class Spans:
    run: PhoenixSpanView
    check: PhoenixSpanView
    write: PhoenixSpanView
    decoy_tool: PhoenixSpanView
    """``list_evidence``: no evaluator scores it."""
    other_run: PhoenixSpanView
    """A run span of another domain: no ``governor.example.*`` attributes."""


def _tools(monitor: PhoenixMonitor) -> None:
    results = {name: ToolResult(text=text) for name, text in _library_texts().items()}
    session: ToolSession = decorate(
        StubToolSession(results), Monitoring(monitor, SpanKind.TOOL), port="tool_session"
    )
    arguments: dict[str, JsonObject] = {"library/write_answer": {"claims": list(CLAIMS)}}
    for i, name in enumerate(results):
        call = ToolCall(id=f"t{i}", name=name, arguments=arguments.get(name, {}))
        asyncio.run(session.call_tool(call))


def _run(monitor: PhoenixMonitor, run_id: str, outcome: JsonObject | None) -> None:
    with monitor.span(RUN_SPAN_NAME, SpanKind.RUN, attributes=run_start_attributes(run_id)) as run:
        run.set_attributes(
            run_end_attributes(
                termination_reason="terminal_success",
                cost=Cost(usd=Decimal("0.01")),
                tool_calls=6,
                phases_visited=["Gather", "Draft", "Review"],
                backtracks=0,
            )
        )
        if outcome is not None:
            run.set_attributes(ExampleOutcomeTelemetry().run_span_attributes(outcome))


@pytest.fixture(scope="module")
def spans() -> Iterator[Spans]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # The judge needs the whole output, so its spans are captured in full.
    monitor = PhoenixMonitor(provider, ContentPolicy(CaptureContent.FULL))
    _tools(monitor)
    _run(
        monitor,
        "run-1",
        {"score": 0.5, "coverage": 0.5, "precision": 1.0, "target_score": 0.8},
    )
    _run(monitor, "run-2", None)
    views = [span_view(s) for s in exporter.get_finished_spans()]
    runs = [v for v in views if v.name == RUN_SPAN_NAME]
    by_name = {v.name: v for v in views}
    yield Spans(
        run=runs[0],
        check=by_name["check_answer"],
        write=by_name["write_answer"],
        decoy_tool=by_name["list_evidence"],
        other_run=runs[1],
    )


@pytest.fixture(scope="module")
def manifest() -> EvalManifest:
    return load_manifest(EVALS / "manifest.json")


# Which spans each evaluator is written for. A new definition must be added here.
TARGETS: dict[str, frozenset[str]] = {
    "answer-score": frozenset({"check"}),
    # Every domain's run span matches; the evaluator answers no_data for others.
    "research-outcome": frozenset({"run", "other_run"}),
    "answer-faithful": frozenset({"write"}),
}
SPAN_NAMES = ("run", "check", "write", "decoy_tool", "other_run")


def _all(manifest: EvalManifest) -> list[str]:
    return [e.name for e in (*manifest.code_evaluators, *manifest.llm_judges)]


def test_every_definition_is_covered(manifest: EvalManifest) -> None:
    assert sorted(_all(manifest)) == sorted(TARGETS)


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


def _code(manifest: EvalManifest, name: str) -> str:
    evaluator = next(e for e in manifest.code_evaluators if e.name == name)
    return (EVALS / evaluator.source).read_text(encoding="utf-8")


def test_the_answer_score_reads_the_librarys_own_line(manifest: EvalManifest, spans: Spans) -> None:
    result = run_code_evaluator(_code(manifest, "answer-score"), spans.check)
    assert result["score"] == 0.5
    assert "coverage 0.5" in str(result["explanation"])


def test_the_outcome_labels_research_runs_and_skips_others(
    manifest: EvalManifest, spans: Spans
) -> None:
    source = _code(manifest, "research-outcome")
    assert run_code_evaluator(source, spans.run)["label"] == "below_target"
    assert run_code_evaluator(source, spans.other_run)["label"] == "no_data"


_VARIABLE = re.compile(r"{{\s*(input|output)(?:\.([a-z_]+))?\s*}}")


def test_the_judges_template_variables_bind(manifest: EvalManifest, spans: Spans) -> None:
    for judge in manifest.llm_judges:
        template = (EVALS / judge.prompt).read_text(encoding="utf-8")
        variables = _VARIABLE.findall(template)
        assert variables, judge.name
        for target in TARGETS[judge.name]:
            view: PhoenixSpanView = getattr(spans, target)
            for side, key in variables:
                value = view.input_value if side == "input" else view.output_value
                assert value, (judge.name, target, side)
                if key:
                    payload = json.loads(value)
                    assert isinstance(payload, dict) and key in payload, (judge.name, side, key)
    # The output the judge reads carries each claim's quote.
    assert NITRATE in (spans.write.output_value or "")
