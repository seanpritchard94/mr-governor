"""Memory triage (plan 5.6): each redacted write is asked durable-and-specific, then stored or dropped.

The triage use is built by the service's own builder (``build_triage``) from
settings, over scripted decision clients registered in the decisions
registry, so the calibration gate, the fallback chain, the escalation and
the spans are the real ones. The composition root is checked with the real
``decisions-api`` and ``llm-judge`` adapters (built, not called).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mcp_types as types
import pytest

from governor_core.composition import Resolver, compose
from governor_core.decisions import (
    CalibrationGateError,
    CalibrationRecord,
    DecisionMode,
    dump_record,
    record_file_name,
)
from governor_core.ports.decisions import (
    DECISIONS_PORT,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Question,
)
from governor_core.ports.guard import Allow, GuardInput, Redact, Verdict
from governor_core.ports.monitor import SpanKind
from governor_core.questions import core_question_catalog, question_digest
from governor_core.registry import AdapterOptions, Registry
from governor_memory_service.settings import MemoryServiceSettings
from governor_memory_service.tools import REMEMBER_SPAN, MemoryAttr, MemoryTools
from governor_memory_service.triage import (
    TRIAGE_QUESTION,
    TriageSettings,
    build_triage,
    triage_policy,
)
from governor_memory_service.wiring import wire
from governor_testkit.decisions import ScriptedDecisionClient
from governor_testkit.guards import AllowingGuard
from governor_testkit.memory import InMemoryMemoryStore
from governor_testkit.monitor import InMemoryMonitor

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only

QUESTION = core_question_catalog().resolve(TRIAGE_QUESTION)
NAME = QUESTION.name
JEV = "jev-1.16.0"  # the core's provisional record: one threshold at 0.6
JUDGE = "claude-haiku-5-5"  # the core's provisional record: lower 0.5, upper 0.84
CALIBRATED = "jev-test-1"  # a calibrated record written per test


class EmailGuard:
    """Redacts one address, as Presidio would."""

    async def check(self, input: GuardInput) -> Verdict:
        if "ann@corp.com" in input.content:
            return Redact(content=input.content.replace("ann@corp.com", "<EMAIL_ADDRESS>"))
        return Allow()


def call(t: MemoryTools, name: str, args: dict[str, Any], token: str) -> types.CallToolResult:
    return asyncio.run(t.call(name, args, authorization=f"Bearer {token}"))


def code(result: types.CallToolResult) -> str:
    assert result.is_error, result
    assert result.structured_content is not None
    return str(result.structured_content["refusal_code"])


def remember_args(**changes: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "content": "age uses '?' as a null marker",
        "kind": "lesson",
        "evidence": {"phase": "Cleaning"},
        "idempotency_key": "run-1/Cleaning/1",
    }
    return {**args, **changes}


class Down:
    """A source that cannot answer (its breaker would count it)."""

    def __init__(self) -> None:
        self.calls = 0

    async def decide(self, input: DecisionInput, questions: tuple[Question, ...]) -> Any:
        self.calls += 1
        raise DecisionUnavailableError("the decision model is down")


class Broken:
    async def decide(self, input: DecisionInput, questions: tuple[Question, ...]) -> Any:
        raise DecisionRequestError("the request was refused as malformed")


def registry(clients: Mapping[str, DecisionClient]) -> Registry[DecisionClient]:
    """The decisions registry, with one scripted adapter that serves each model's client."""
    reg = Registry(DECISIONS_PORT, entry_points=lambda group: [])

    def load(options: AdapterOptions) -> DecisionClient:
        return clients[str(options["model"])]

    reg.register("scripted", load)
    return reg


def source(name: str, model: str) -> dict[str, Any]:
    return {"name": name, "model": model, "client": {"adapter": "scripted"}}


def settings(**changes: Any) -> TriageSettings:
    fields: dict[str, Any] = {"sources": [source("decisions-api", JEV)]}
    fields.update(changes)
    return TriageSettings.model_validate(fields)


def calibrated_dir(tmp_path: Path) -> str:
    """A deployment directory with a calibrated record for :data:`CALIBRATED` (0.3 to 0.6)."""
    record = CalibrationRecord.model_validate(
        {
            "question": TRIAGE_QUESTION,
            "question_digest": question_digest(QUESTION),
            "model": CALIBRATED,
            "status": "calibrated",
            "adverse": {"when": False},
            "thresholds": {"lower": 0.3, "upper": 0.6},
            "basis": "a test",
            "dataset": "phoenix:triage@v1",
            "targets": {},
            "metrics": {
                "examples": 40,
                "adverse": 20,
                "clear": 20,
                "false_positive_rate": 0,
                "miss_rate": 0,
                "uncertain_rate": 0,
                "adverse_recall": 1,
            },
            "fitted_on": "2026-12-28",
        }
    )
    root = tmp_path / "records"
    root.mkdir()
    (root / record_file_name(TRIAGE_QUESTION, CALIBRATED)).write_text(dump_record(record))
    return str(root)


def triage_tools(
    tokens: Tokens,
    store: InMemoryMemoryStore,
    clients: Mapping[str, DecisionClient],
    triage: TriageSettings,
    monitor: InMemoryMonitor | None = None,
) -> MemoryTools:
    monitor = monitor or InMemoryMonitor()
    use = build_triage(triage, Resolver(), registry(clients), monitor)
    return MemoryTools(
        store=store,
        guard=EmailGuard(),
        classifier=AllowingGuard(),
        verifier=tokens.verifier(),
        triage=use,
        monitor=monitor,
    )


def data(result: types.CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result
    assert result.structured_content is not None
    return dict(result.structured_content)


def test_a_durable_specific_item_is_stored_and_the_question_sees_the_redacted_content(
    tokens: Tokens,
) -> None:
    store = InMemoryMemoryStore()
    jev = ScriptedDecisionClient({NAME: 0.92})
    t = triage_tools(tokens, store, {JEV: jev}, settings())
    content = "winsorize takes limits=[low, high]; ann@corp.com found it"
    out = data(call(t, "remember", remember_args(content=content), tokens.mint()))
    assert out["stored"] is True and out["id"] in store.items
    assert out["triage"]["action"] == "proceed" and out["triage"]["outcome"] == "clear"
    # Asked once, after redaction: the model never sees the address.
    (asked,) = jev.calls
    assert asked.input.text == content.replace("ann@corp.com", "<EMAIL_ADDRESS>")
    assert [q.ref for q in asked.questions] == [TRIAGE_QUESTION]


def test_advisory_by_default_so_an_adverse_item_is_kept_and_flagged(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = triage_tools(tokens, store, {JEV: ScriptedDecisionClient({NAME: 0.1})}, settings())
    result = call(t, "remember", remember_args(content="Phase 2 is done."), tokens.mint())
    out = data(result)
    assert out["stored"] is True and len(store.items) == 1
    assert out["triage"]["action"] == "flag" and out["triage"]["would_act"] == "deny"
    assert "flagged" in result.content[0].text  # type: ignore[union-attr]


def test_shadow_stores_everything(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = triage_tools(
        tokens,
        store,
        {JEV: ScriptedDecisionClient({NAME: 0.1})},
        settings(mode="shadow"),
    )
    out = data(call(t, "remember", remember_args(), tokens.mint()))
    assert out["stored"] is True
    assert out["triage"]["action"] == "proceed" and out["triage"]["would_act"] == "deny"


def test_enforce_drops_an_adverse_item_without_an_error(tokens: Tokens, tmp_path: Path) -> None:
    store = InMemoryMemoryStore()
    monitor = InMemoryMonitor()
    t = triage_tools(
        tokens,
        store,
        {CALIBRATED: ScriptedDecisionClient({NAME: 0.2})},
        settings(
            sources=[source("decisions-api", CALIBRATED)],
            mode="enforce",
            calibration_dir=calibrated_dir(tmp_path),
        ),
        monitor,
    )
    result = call(t, "remember", remember_args(content="Phase 2 is done."), tokens.mint())
    # A drop is a success, so the engine's outbox does not retry it.
    out = data(result)
    assert out["stored"] is False and out["id"] is None
    assert out["triage"]["action"] == "deny" and out["triage"]["outcome"] == "adverse"
    assert store.items == {}

    # The write's span names the write and holds the triage's decision span.
    (write,) = monitor.by_name(REMEMBER_SPAN)
    assert write.kind is SpanKind.TOOL
    assert write.attributes[MemoryAttr.IDEMPOTENCY_KEY] == "run-1/Cleaning/1"
    assert write.attributes[MemoryAttr.RUN_ID] == "run-1"
    assert write.attributes[MemoryAttr.STORED] is False
    assert write.attributes[MemoryAttr.TRIAGE_ACTION] == "deny"
    (decision,) = monitor.by_name("decision.memory-triage")
    assert decision.parent is write and decision.kind is SpanKind.DECISION


def test_enforce_fails_closed_when_no_source_answers(tokens: Tokens, tmp_path: Path) -> None:
    store = InMemoryMemoryStore()
    t = triage_tools(
        tokens,
        store,
        {CALIBRATED: Down()},
        settings(
            sources=[source("decisions-api", CALIBRATED)],
            mode="enforce",
            calibration_dir=calibrated_dir(tmp_path),
        ),
    )
    result = call(t, "remember", remember_args(), tokens.mint())
    # An error, so the outbox keeps the item and retries it later.
    assert code(result) == "triage_unavailable"
    assert store.items == {}


def test_advisory_stores_when_no_source_answers(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    down = Down()
    t = triage_tools(tokens, store, {JEV: down}, settings())
    out = data(call(t, "remember", remember_args(), tokens.mint()))
    assert out["stored"] is True and down.calls == 1
    assert out["triage"]["outcome"] == "unavailable" and out["triage"]["source"] == "fail_mode"


def test_a_request_error_is_never_stored_untriaged(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = triage_tools(tokens, store, {JEV: Broken()}, settings())
    assert code(call(t, "remember", remember_args(), tokens.mint())) == "triage_unavailable"
    assert store.items == {}


def test_the_judge_answers_when_the_decision_model_is_down(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    judge = ScriptedDecisionClient({NAME: 0.95})
    t = triage_tools(
        tokens,
        store,
        {JEV: Down(), JUDGE: judge},
        settings(sources=[source("decisions-api", JEV), source("llm-judge", JUDGE)]),
    )
    out = data(call(t, "remember", remember_args(), tokens.mint()))
    assert out["stored"] is True
    assert out["triage"]["source"] == "llm-judge" and out["triage"]["outcome"] == "clear"


def test_a_refusal_escalates_to_the_judge(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    judge = ScriptedDecisionClient({NAME: 0.6})  # risk 0.4: below the judge's lower 0.5
    t = triage_tools(
        tokens,
        store,
        # Jev refuses (unscripted), and a refusal escalates to the judge.
        {JEV: ScriptedDecisionClient(), JUDGE: judge},
        settings(escalation=source("llm-judge", JUDGE)),
    )
    out = data(call(t, "remember", remember_args(), tokens.mint()))
    assert out["triage"]["escalated"] is True and out["triage"]["source"] == "llm-judge"
    assert out["triage"]["action"] == "proceed" and len(judge.calls) == 1


def test_without_triage_every_redacted_write_is_stored(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    t = MemoryTools(
        store=store, guard=EmailGuard(), classifier=AllowingGuard(), verifier=tokens.verifier()
    )
    out = data(call(t, "remember", remember_args(), tokens.mint()))
    assert out["stored"] is True and "triage" not in out


def test_the_policy_drops_adverse_and_flags_what_it_cannot_settle() -> None:
    policy = triage_policy(DecisionMode.ENFORCE, escalate_to=None)
    assert policy.question == TRIAGE_QUESTION and policy.adverse.when is False
    assert policy.on_adverse == "deny" and policy.on_uncertain == "flag"
    assert policy.can_block
    escalating = triage_policy(DecisionMode.ADVISORY, escalate_to="llm-judge")
    assert escalating.on_uncertain == "escalate" and escalating.on_refusal == "escalate"
    assert escalating.escalation is not None and escalating.escalation.unresolved == "flag"
    assert not escalating.can_block


def test_enforce_on_the_provisional_records_stops_start_up() -> None:
    with pytest.raises(CalibrationGateError, match="must be calibrated"):
        build_triage(
            settings(mode="enforce"),
            Resolver(),
            registry({JEV: ScriptedDecisionClient()}),
            InMemoryMonitor(),
        )


def test_a_source_without_a_record_stops_start_up() -> None:
    with pytest.raises(CalibrationGateError, match="no calibration record"):
        build_triage(
            settings(sources=[source("decisions-api", "jev-9.9.9")]),
            Resolver(),
            registry({"jev-9.9.9": ScriptedDecisionClient()}),
            InMemoryMonitor(),
        )


def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, triage: str) -> None:
    monkeypatch.setenv(
        "GOVERNOR_STORE", f'{{"adapter": "fs", "options": {{"root": "{tmp_path}"}}}}'
    )
    monkeypatch.setenv(
        "GOVERNOR_TOKENS",
        '{"jwks_url": "https://engine:8443/.well-known/jwks.json", "issuer": "https://engine:8443"}',
    )
    monkeypatch.setenv(
        "GOVERNOR_CLASSIFIER",
        '{"adapter": "guard-service", "options": {"url": "https://guard-service:8443"}}',
    )
    monkeypatch.setenv("GOVERNOR_TRIAGE", triage)


JEV_SOURCE = (
    '{"name": "decisions-api", "model": "jev-1.16.0", "client": {"adapter": "decisions-api", '
    '"options": {"base_url": "https://gateway:4443"}}}'
)
JUDGE_SOURCE = (
    '{"name": "llm-judge", "model": "claude-haiku-5-5", "client": {"adapter": "llm-judge", '
    '"options": {"client": {"adapter": "anthropic", "options": {"base_url": "https://gateway:4443"}}}}}'
)


def test_the_composition_root_builds_triage_from_the_real_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(
        monkeypatch,
        tmp_path,
        f'{{"sources": [{JEV_SOURCE}, {JUDGE_SOURCE}], "escalation": {JUDGE_SOURCE}}}',
    )
    app, report = compose(MemoryServiceSettings, wire)
    assert report.degraded == ()
    ports = [r.port for r in report.resolutions]
    # Each source built once: the judge is both the last link and the escalation.
    assert ports.count("decisions") == 2
    assert app is not None


def test_the_composition_root_refuses_enforce_on_provisional_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _env(monkeypatch, tmp_path, f'{{"sources": [{JEV_SOURCE}], "mode": "enforce"}}')
    with pytest.raises(CalibrationGateError):
        compose(MemoryServiceSettings, wire)


def test_triage_runs_after_redaction_in_one_call_per_write(tokens: Tokens) -> None:
    store = InMemoryMemoryStore()
    jev = ScriptedDecisionClient({NAME: 0.9})
    t = triage_tools(tokens, store, {JEV: jev}, settings())
    for seq in (1, 2):
        data(
            call(
                t,
                "remember",
                remember_args(idempotency_key=f"run-1/Cleaning/{seq}"),
                tokens.mint(),
            )
        )
    assert len(jev.calls) == 2
    # A write refused before triage (a phase token) asks nothing.
    assert code(call(t, "remember", remember_args(), tokens.phase())) == "forbidden"
    assert len(jev.calls) == 2
