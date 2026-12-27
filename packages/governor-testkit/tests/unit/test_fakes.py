"""The testkit's small fakes: monitor, event sink, decisions, stores, memory, transport."""

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

import pytest
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCRequest

from governor_core.events import EventBus, Origin, PhaseStarted, RunFinished
from governor_core.ports.all import ALL_PORTS
from governor_core.ports.decisions import (
    DecisionInput,
    Probability,
    Question,
    QuestionKind,
    Refused,
)
from governor_core.ports.memory import MemoryItem, MemoryUnavailableError
from governor_core.ports.monitor import SpanKind
from governor_core.ports.run_store import RunStoreError, RunStoreReader, StoredRef, StoreTree
from governor_testkit.contracts import CONTRACTS
from governor_testkit.decisions import ScriptedDecisionClient
from governor_testkit.events import EventSink
from governor_testkit.gateway import through_json
from governor_testkit.memory import InMemoryMemoryStore
from governor_testkit.monitor import InMemoryMonitor
from governor_testkit.scripted_llm import ScriptError
from governor_testkit.stores import FakeRunStore

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def test_every_port_has_a_contract_suite() -> None:
    assert set(CONTRACTS) == {port.name for port in ALL_PORTS}


# ----- InMemoryMonitor (GOVERNOR's tests, ported) --------------------------------


def test_nesting_follows_call_context() -> None:
    mon = InMemoryMonitor()
    with mon.span("run", SpanKind.RUN):
        with mon.span("phase", SpanKind.PHASE), mon.span("tool", SpanKind.TOOL):
            pass
        with mon.span("phase2", SpanKind.PHASE):
            pass
    run_span, phase, tool, phase2 = mon.spans
    assert run_span.parent is None
    assert phase.parent is run_span
    assert tool.parent is phase
    assert phase2.parent is run_span
    assert all(s.ended for s in mon.spans)
    assert mon.by_kind(SpanKind.PHASE) == [phase, phase2]


def test_exception_is_recorded_and_propagates() -> None:
    mon = InMemoryMonitor()
    with pytest.raises(RuntimeError), mon.span("t", SpanKind.TOOL):
        raise RuntimeError("bad")
    assert isinstance(mon.spans[0].error, RuntimeError)
    assert mon.spans[0].ended


def test_nesting_survives_await_points() -> None:
    mon = InMemoryMonitor()

    async def inner() -> None:
        await asyncio.sleep(0)
        with mon.span("child", SpanKind.TOOL):
            await asyncio.sleep(0)

    async def outer() -> None:
        with mon.span("parent", SpanKind.PHASE):
            await inner()

    run(outer())
    assert mon.spans[1].parent is mon.spans[0]


def test_inject_writes_the_current_spans_traceparent() -> None:
    mon = InMemoryMonitor()
    carrier: dict[str, str] = {}
    mon.inject(carrier)
    assert carrier == {}
    with mon.span("run", SpanKind.RUN), mon.span("phase", SpanKind.PHASE) as phase:
        mon.inject(carrier)
    root, child = mon.spans
    assert carrier["traceparent"] == child.traceparent
    assert child.trace_id == root.trace_id
    assert phase is child


# ----- EventSink ----------------------------------------------------------------------


def test_the_sink_records_every_event_in_order() -> None:
    bus = EventBus()
    sink = EventSink.attached(bus)
    started = PhaseStarted(run_id="r", origin=Origin.ENGINE, occurred_at=NOW, phase="P", visit=0)
    finished = RunFinished(
        run_id="r", origin=Origin.ENGINE, occurred_at=NOW, termination_reason="terminal_success"
    )
    bus.publish(started)
    bus.publish(finished)
    assert sink.events == [started, finished]
    assert sink.of_type(RunFinished) == [finished]
    assert sink.kinds() == ["phase_started", "run_finished"]
    sink.detach()
    bus.publish(started)
    assert len(sink.events) == 2


# ----- ScriptedDecisionClient ---------------------------------------------------------

PREDICATE = Question(name="q.ok", version=1, kind=QuestionKind.PREDICATE, instructions="Is it ok?")
CHOICE = Question(
    name="q.pick", version=1, kind=QuestionKind.CHOICE, instructions="Pick.", options=("a", "b")
)


def test_answers_are_built_from_the_script_and_calls_recorded() -> None:
    client = ScriptedDecisionClient({"q.ok": 0.7, "q.pick": {"a": 0.5, "b": 0.5}})
    answers = run(client.decide(DecisionInput(text="x"), (PREDICATE, CHOICE)))
    assert answers[0] == Probability(question="q.ok", p=0.7)
    assert answers[1].kind == "distribution"
    assert client.calls[0].questions == (PREDICATE, CHOICE)


def test_unscripted_questions_are_refused_or_fail_when_strict() -> None:
    (answer,) = run(ScriptedDecisionClient().decide(DecisionInput(text="x"), (PREDICATE,)))
    assert isinstance(answer, Refused)
    with pytest.raises(ScriptError):
        run(ScriptedDecisionClient(strict=True).decide(DecisionInput(text="x"), (PREDICATE,)))


def test_an_answer_that_does_not_fit_its_question_is_a_script_error() -> None:
    client = ScriptedDecisionClient({"q.pick": 0.5, "q.ok": {"a": 1.0}})
    with pytest.raises(ScriptError):
        run(client.decide(DecisionInput(text="x"), (CHOICE,)))
    with pytest.raises(ScriptError):
        run(client.decide(DecisionInput(text="x"), (PREDICATE,)))


# ----- Stores and memory ---------------------------------------------------------------


def test_the_fake_run_store_records_writes_and_can_fail() -> None:
    store = FakeRunStore()
    ref = StoredRef(run_id="r", tree=StoreTree.RECORDS, name="audit.jsonl")
    run(store.write(ref, b"{}"))
    assert store.writes == [ref]
    assert run(store.entries("r", StoreTree.RECORDS)) == {"audit.jsonl": b"{}"}
    reader = store.reader()
    assert isinstance(reader, RunStoreReader)
    assert not hasattr(reader, "write")
    store.fail_writes = RunStoreError("disk full")
    with pytest.raises(RunStoreError, match="disk full"):
        run(store.write(ref, b"again"))


def test_the_memory_store_can_be_made_unavailable() -> None:
    store = InMemoryMemoryStore()
    store.available = False
    item = MemoryItem(scope="s", kind="k", content="c", idempotency_key="i")
    with pytest.raises(MemoryUnavailableError):
        run(store.add(item))


# ----- WireTransport -------------------------------------------------------------------


def test_messages_survive_a_json_round_trip() -> None:
    message = SessionMessage(
        JSONRPCRequest(
            jsonrpc="2.0",
            id=7,
            method="tools/call",
            params={"name": "echo", "arguments": {"text": "hé"}},
        )
    )
    again = through_json(message)
    assert again.message == message.message
    assert again.message is not message.message


def test_every_contract_suite_runs_against_an_adapter_here() -> None:
    """Phase 0's exit: every suite passes against the null and stub adapters."""
    from pathlib import Path

    contract_tests = Path(__file__).parents[1] / "contract"
    text = "\n".join(p.read_text(encoding="utf-8") for p in contract_tests.glob("test_*.py"))
    for suite in CONTRACTS.values():
        assert f"({suite.__name__})" in text, f"no adapter runs {suite.__name__}"


def test_a_scripted_bool_is_not_a_probability() -> None:
    with pytest.raises(ScriptError):
        run(ScriptedDecisionClient({"q.ok": True}).decide(DecisionInput(text="x"), (PREDICATE,)))
