"""Every port of architecture section 6 exists, with its fail mode, and its
null object or stub behaves as documented."""

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import HttpUrl, SecretStr, ValidationError

from governor_core.composition import Resolver, compose
from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.errors import AdapterStartError, UnknownAdapterError
from governor_core.fail_mode import FailMode
from governor_core.hooks import PhaseHooks
from governor_core.lifecycle import Budgets, LifecycleSchema
from governor_core.policy import PolicyModel, QualifiedTool, Role, RoleKind
from governor_core.ports.all import ALL_PORTS, MEMORY_PORT, MODEL_PORT, MONITOR_PORT
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus, InMemoryCallLog, spend_of
from governor_core.ports.credentials import StubCredentialIssuer, TokenRequest
from governor_core.ports.decisions import (
    DecisionInput,
    Distribution,
    Probability,
    Question,
    QuestionKind,
    Refused,
    StubDecisionClient,
)
from governor_core.ports.domain import DomainPack, StubDomainPack
from governor_core.ports.guard import Block, GuardInput, GuardPoint, StubGuard
from governor_core.ports.launcher import ImageRef, LaunchRequest, StubToolServerLauncher
from governor_core.ports.memory import (
    MemoryItem,
    MemoryQuery,
    MemoryUnavailableError,
    NullMemoryStore,
)
from governor_core.ports.model import (
    ModelClient,
    ModelRequest,
    ModelResponse,
    StopReason,
    StubModelClient,
)
from governor_core.ports.monitor import Monitor, NoopMonitor, SpanKind
from governor_core.ports.policy_compiler import StubPolicyCompiler
from governor_core.ports.run_store import EntryNotFoundError, InMemoryRunStore, StoredRef, StoreTree
from governor_core.ports.runtime import AgentRuntime, PhaseOutcome, PhaseSpec, StubAgentRuntime
from governor_core.ports.tools import (
    StubToolSession,
    ToolAuthorizationError,
    ToolNameError,
    ToolSession,
)
from governor_core.registry import NULL_ADAPTER, Port, Registry
from governor_core.types import Cost, Message, Section, Source, ToolCall, ToolResult, ToolSpec
from governor_core.types import Role as MessageRole

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

# Architecture section 6's table, with the fail mode principle 5 gives each port.
SECTION_6 = {
    "agent_runtime": FailMode.CLOSED,
    "model": FailMode.CLOSED,
    "tool_session": FailMode.CLOSED,
    "tool_server_launcher": FailMode.CLOSED,
    "run_store": FailMode.CLOSED,
    "credential_issuer": FailMode.CLOSED,
    "policy_compiler": FailMode.CLOSED,
    "call_log": FailMode.CLOSED,
    "decisions": FailMode.CLOSED,
    "memory": FailMode.OPEN,
    "guard": FailMode.CLOSED,
    "monitor": FailMode.OPEN,
    "domain": FailMode.CLOSED,
}


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def test_every_section_6_port_is_declared_with_its_fail_mode() -> None:
    assert {p.name: p.fail_mode for p in ALL_PORTS} == SECTION_6


@pytest.mark.parametrize("port", ALL_PORTS, ids=lambda p: p.name)
def test_registry_applies_the_fail_mode(port: Port[Any]) -> None:
    registry = Registry(port, entry_points=lambda group: ())

    def broken(options: object) -> object:
        raise RuntimeError("backend down")

    registry.register("broken", broken)
    if port.fail_mode is FailMode.OPEN:
        resolution = registry.resolve("broken")
        assert resolution.degraded
        assert type(resolution.instance) is type(registry.create(NULL_ADAPTER))
    else:
        assert NULL_ADAPTER not in registry.names()
        with pytest.raises(AdapterStartError):
            registry.create("broken")
        with pytest.raises(UnknownAdapterError):
            registry.create(NULL_ADAPTER)


class _Settings(GovernorSettings):
    monitor: AdapterSelection = AdapterSelection(adapter=NULL_ADAPTER)
    model: AdapterSelection


def test_a_composition_root_wires_ports_from_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOVERNOR_MODEL__ADAPTER", "stub")
    monitors = Registry(MONITOR_PORT, entry_points=lambda group: ())
    models = Registry(MODEL_PORT, entry_points=lambda group: ())
    models.register("stub", lambda options: StubModelClient([]))

    def wire(settings: _Settings, adapters: Resolver) -> tuple[Monitor, ModelClient]:
        return adapters.resolve(monitors, settings.monitor), adapters.resolve(
            models, settings.model
        )

    (monitor, model), report = compose(_Settings, wire)
    assert isinstance(monitor, NoopMonitor)
    assert isinstance(model, ModelClient)
    assert report.degraded == ()


# ----- Null objects -------------------------------------------------------------


def test_noop_monitor_propagates_errors_and_records_nothing() -> None:
    monitor = NoopMonitor()
    assert isinstance(monitor, Monitor)
    with pytest.raises(ValueError, match="boom"):
        with monitor.span("x", SpanKind.PHASE, attributes={"a": 1}) as span:
            span.set_input({"k": "v"})
            span.record_error("ignored")
            raise ValueError("boom")
    carrier: dict[str, str] = {}
    monitor.inject(carrier)
    assert carrier == {}
    monitor.shutdown()
    monitor.shutdown()


def test_null_memory_recalls_nothing_and_refuses_writes() -> None:
    store = NullMemoryStore()
    assert run(store.search(MemoryQuery(scope="s", text="q"))) == ()
    item = MemoryItem(scope="s", kind="fact", content="c", idempotency_key="r/p/1")
    with pytest.raises(MemoryUnavailableError):
        run(store.add(item))
    assert isinstance(MEMORY_PORT.null and MEMORY_PORT.null(), NullMemoryStore)


# ----- Stubs ----------------------------------------------------------------------


def _reply(text: str = "done") -> ModelResponse:
    return ModelResponse(
        message=Message(
            role=MessageRole.ASSISTANT, content=(Section(text=text, source=Source.MODEL),)
        ),
        stop_reason=StopReason.END_TURN,
        model="m",
        cost=Cost(usd=Decimal("0.01")),
    )


def _request() -> ModelRequest:
    user = Message(role=MessageRole.USER, content=(Section(text="hi", source=Source.INSTRUCTION),))
    return ModelRequest(model="m", messages=(user,), max_tokens=10)


def test_stub_model_client_replays_then_fails() -> None:
    client = StubModelClient([_reply()])
    assert run(client.complete(_request())).stop_reason is StopReason.END_TURN
    with pytest.raises(Exception, match="no scripted responses"):
        run(client.complete(_request()))
    assert len(client.requests) == 2


def test_model_response_must_be_an_assistant_message() -> None:
    user = Message(role=MessageRole.USER, content=(Section(text="x", source=Source.README),))
    with pytest.raises(ValidationError):
        ModelResponse(message=user, stop_reason=StopReason.OTHER, model="m")


def test_stub_tool_session_denies_tools_it_does_not_serve() -> None:
    session = StubToolSession({"notes/search": ToolResult(text="ok")})
    assert isinstance(session, ToolSession)
    assert [s.name for s in run(session.list_tools())] == ["notes/search"]
    assert run(session.call_tool(ToolCall(id="1", name="notes/search"))).text == "ok"
    with pytest.raises(ToolAuthorizationError) as denied:
        run(session.call_tool(ToolCall(id="2", name="notes/delete")))
    assert denied.value.tool == QualifiedTool.parse("notes/delete")
    with pytest.raises(ToolNameError):
        run(session.call_tool(ToolCall(id="3", name="notes_search")))


def test_stub_launcher_tracks_launch_and_idempotent_remove() -> None:
    launcher = StubToolServerLauncher()
    image = ImageRef(repository="ds-tools", digest="sha256:" + "a" * 64)
    target = run(launcher.launch(LaunchRequest(run_id="run-1", target="ds-tools", image=image)))
    assert target.endpoint == HttpUrl("http://gateway.invalid/runs/run-1/mcp")
    assert launcher.running
    run(launcher.remove(target))
    run(launcher.remove(target))
    assert not launcher.running


def test_launch_requires_a_digest_and_a_valid_target() -> None:
    with pytest.raises(ValidationError):
        ImageRef(repository="ds-tools", digest="latest")
    image = ImageRef(repository="ds-tools", digest="sha256:" + "b" * 64)
    with pytest.raises(ValidationError):
        LaunchRequest(run_id="run-1", target="ds_tools", image=image)


def test_in_memory_run_store_round_trips_and_lists_by_run_and_tree() -> None:
    store = InMemoryRunStore()
    a = StoredRef(run_id="run-1", tree=StoreTree.RECORDS, name="phases/0.json")
    b = StoredRef(run_id="run-1", tree=StoreTree.ARTIFACTS, name="oof.csv")
    run(store.write(a, b"{}"))
    run(store.write(b, b"x"))
    assert run(store.read(a)) == b"{}"
    assert run(store.list("run-1", StoreTree.RECORDS)) == (a,)
    assert run(store.list("run-1", StoreTree.RECORDS, prefix="audit")) == ()
    with pytest.raises(EntryNotFoundError):
        run(store.read(StoredRef(run_id="run-2", tree=StoreTree.RECORDS, name="phases/0.json")))


@pytest.mark.parametrize("name", ["../other/x", "a/../b", "/abs", "a//b", ".", "a/./b", ""])
def test_entry_names_cannot_leave_their_tree(name: str) -> None:
    with pytest.raises(ValidationError):
        StoredRef(run_id="run-1", tree=StoreTree.ARTIFACTS, name=name)


def test_run_ids_are_path_safe() -> None:
    with pytest.raises(ValidationError):
        StoredRef(run_id="../run", tree=StoreTree.ARTIFACTS, name="x")


def test_stub_issuer_mints_a_secret_token_with_the_requested_lifetime() -> None:
    issuer = StubCredentialIssuer(clock=lambda: NOW)
    request = TokenRequest(
        run_id="run-1",
        sub="run-1/phase-0",
        role="ds.cleaning",
        deny=frozenset({QualifiedTool.parse("ds-tools/resample")}),
        audience=("mcp-gateway",),
        ttl=timedelta(minutes=5),
    )
    token = run(issuer.mint(request))
    assert token.expires_at == NOW + timedelta(minutes=5)
    assert "stub." not in repr(token)
    assert run(issuer.jwks()) == {"keys": []}
    with pytest.raises(ValidationError):
        TokenRequest(run_id="run-1", sub="s", role="Bad Role", audience=("a",), ttl=timedelta(1))
    with pytest.raises(ValidationError):
        TokenRequest(run_id="run-1", sub="s", role="r", audience=("a",), ttl=timedelta(0))


def test_stub_policy_compiler_is_deterministic() -> None:
    role = Role(name="r", kind=RoleKind.AGENT, tools=frozenset({QualifiedTool.parse("t/a")}))
    policy = PolicyModel(roles={"r": role}, catalog=frozenset(role.tools))
    compiled = StubPolicyCompiler().compile(policy, {"r": Budgets(tool_calls=3)})
    assert compiled == StubPolicyCompiler().compile(policy, {"r": Budgets(tool_calls=3)})
    assert '"t/a"' in compiled.files["policy.json"]


def test_call_log_spend_excludes_job_status_polls() -> None:
    log = InMemoryCallLog()
    tool = QualifiedTool.parse("ds-tools/fit")
    poll = QualifiedTool.parse("ds-tools/job_status")
    common: dict[str, Any] = {"sub": "run-1/phase-0", "jti": "j", "occurred_at": NOW}
    log.append(
        CallRecord(
            kind=CallKind.MODEL,
            status=CallStatus.OK,
            model="m",
            cost=Cost(usd=Decimal("0.5")),
            **common,
        )
    )
    log.append(CallRecord(kind=CallKind.TOOL, status=CallStatus.OK, tool=tool, **common))
    log.append(CallRecord(kind=CallKind.TOOL, status=CallStatus.DENIED, tool=tool, **common))
    log.append(
        CallRecord(kind=CallKind.TOOL, status=CallStatus.OK, tool=poll, job_status=True, **common)
    )
    records = run(log.records("run-1/phase-0"))
    spent = spend_of(records)
    assert (spent.turns, spent.tool_calls, spent.cost_usd) == (1, 2, Decimal("0.5"))
    assert run(log.records("other")) == ()
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.MODEL, status=CallStatus.OK, tool=tool, **common)


def test_a_limit_refusal_names_no_tool_and_spends_nothing() -> None:
    common: dict[str, Any] = {"sub": "run-1/phase-0", "jti": "j1", "occurred_at": NOW}
    limited = CallRecord(kind=CallKind.TOOL, status=CallStatus.LIMITED, **common)
    assert spend_of([limited]).tool_calls == 0
    tool = QualifiedTool.parse("t/a")
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.TOOL, status=CallStatus.LIMITED, tool=tool, **common)
    # A model call over the limit (plan 3.3) names no model either.
    model_limited = CallRecord(kind=CallKind.MODEL, status=CallStatus.LIMITED, **common)
    assert spend_of([model_limited]).turns == 0
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.TOOL, status=CallStatus.OK, **common)


def test_a_model_record_names_its_model_when_it_succeeded() -> None:
    common: dict[str, Any] = {"sub": "run-1/phase-0", "jti": "j1", "occurred_at": NOW}
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.MODEL, status=CallStatus.OK, **common)
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.MODEL, status=CallStatus.UNROUTED, **common)
    with pytest.raises(ValidationError):
        CallRecord(
            kind=CallKind.MODEL,
            status=CallStatus.OK,
            model="m",
            tool=QualifiedTool.parse("t/a"),
            **common,
        )
    denied = CallRecord(kind=CallKind.MODEL, status=CallStatus.DENIED, role="r", **common)
    assert spend_of([denied]).turns == 1, "the gateway took the attempt"


def test_an_unrouted_call_names_no_tool_and_counts_against_the_budget() -> None:
    common: dict[str, Any] = {"sub": "run-1/phase-0", "jti": "j1", "occurred_at": NOW}
    unrouted = CallRecord(kind=CallKind.TOOL, status=CallStatus.UNROUTED, **common)
    assert spend_of([unrouted]).tool_calls == 1
    with pytest.raises(ValidationError):
        CallRecord(
            kind=CallKind.TOOL,
            status=CallStatus.UNROUTED,
            tool=QualifiedTool.parse("t/a"),
            **common,
        )
    with pytest.raises(ValidationError):
        CallRecord(kind=CallKind.MODEL, status=CallStatus.UNROUTED, **common)


def test_stub_decision_client_refuses_unscripted_questions() -> None:
    predicate = Question(name="injection", version=1, kind=QuestionKind.PREDICATE, instructions="?")
    choice = Question(
        name="tier",
        version=1,
        kind=QuestionKind.CHOICE,
        instructions="?",
        options=("fast", "standard"),
    )
    client = StubDecisionClient({"injection": Probability(question="injection", p=0.1)})
    answers = run(client.decide(DecisionInput(text="x"), (predicate, choice)))
    assert isinstance(answers[0], Probability)
    assert isinstance(answers[1], Refused)
    with pytest.raises(ValidationError):
        Question(name="q", version=1, kind=QuestionKind.SCORE, instructions="?", options=("one",))
    with pytest.raises(ValidationError):
        Distribution(question="tier", probabilities={"fast": 0.5, "standard": 0.4})


def test_stub_guard_has_no_default_verdict() -> None:
    guard = StubGuard(Block(reason="secret"))
    verdict = run(guard.check(GuardInput(point=GuardPoint.FINAL_OUTPUT, content="x")))
    assert isinstance(verdict, Block)
    with pytest.raises(TypeError):
        StubGuard()  # type: ignore[call-arg]  # deliberately missing


def _spec(**overrides: object) -> PhaseSpec:
    fields: dict[str, object] = {
        "run_id": "run-1",
        "phase": "Cleaning",
        "visit": 0,
        "system": (Section(text="clean", source=Source.INSTRUCTION),),
        "mcp_url": "https://gateway:8443/runs/run-1/mcp",
        "token": SecretStr("t"),
        "model_tier": "standard",
        "model": "m",
        "triggers": ("success", "data_issue"),
        "finish_tool": ToolSpec(name="signal_transition"),
    }
    fields.update(overrides)
    return PhaseSpec.model_validate(fields)


def test_phase_spec_needs_a_deadline_when_budgets_set_one() -> None:
    with pytest.raises(ValidationError):
        _spec(budgets=Budgets(deadline_seconds=60))
    assert _spec(budgets=Budgets(deadline_seconds=60), deadline=NOW).deadline == NOW
    assert "**" in repr(_spec().token)


def test_stub_runtime_returns_its_outcome() -> None:
    outcome = PhaseOutcome(trigger="success")
    runtime = StubAgentRuntime(outcome)
    assert isinstance(runtime, AgentRuntime)
    assert run(runtime.run_phase(_spec(), PhaseHooks())) == outcome


def test_stub_domain_pack_satisfies_the_port(example_schema: LifecycleSchema) -> None:
    pack = StubDomainPack(example_schema)
    assert isinstance(pack, DomainPack)
    assert pack.name == example_schema.domain
    assert pack.engine_policy().declared_tools == frozenset()


def test_phase_spec_masks_its_token_except_on_the_wire() -> None:
    spec = _spec(token=SecretStr("phase-token-123"))
    assert "phase-token-123" not in spec.model_dump_json()
    assert "phase-token-123" not in repr(spec)
    wire = spec.to_wire()
    assert '"token":"phase-token-123"' in wire
    assert PhaseSpec.model_validate_json(wire).token.get_secret_value() == "phase-token-123"
