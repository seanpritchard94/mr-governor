"""The parity suite (plan 1.8): GOVERNOR's scripted end-to-end scenarios, on mr-governor.

GOVERNOR's ``tests/e2e`` drove its real engine and server with the LLM
swapped for a ``ScriptedOrchestrator``. Here every scenario runs the real
engine path of the engine service (``RunManager`` over ``WorkflowEngine``,
with the audit recorder), the data-science pack, and a real ds-tools server
built by the MCP kit and launched per run behind the testkit's fake gateway,
which enforces the roles the engine compiled. Each visit runs with the
worker's gate chain on one of the two shipped runtimes, and every scenario
runs on both (plan 7.3): the reference runtime, and the Pydantic AI runtime,
whose loop the same scripts drive through ``client_models``. Only the model
is scripted (:class:`~governor_testkit.scripted_runtime.ScriptedRuntime`). The run store
is the real ``runstore-fs`` on a temporary directory.

Two transports:

- **in process** (every scenario): the engine dispatches with
  ``InProcessDispatcher`` and the sessions reach the fake gateway in process;
- **over HTTP** (a few scenarios): the engine's ``HttpPhaseDispatcher``
  drives the real agent-worker app, served by uvicorn, and every tool
  session (the worker's and the engine's) speaks MCP streamable HTTP to the
  fake gateway shaped like agentgateway (``HttpGateway``).

A third layer, at the end of this module, runs some scenarios through the
compose stack (1.7) when it is up: the containers, the real agentgateway
and HTTPS, on the runtime the stack's worker runs (``MRG_RUNTIME``); on the
Pydantic AI runtime it also checks that the worker's spans nest under the
engine's phase spans in Phoenix. What no layer here proves: the gateway's enforcement (Phase 2)
and a live model (from 2.6).

**Scenario files** (``scenarios/*.yaml``) are data, so the compose layer
can load the same files. Each holds the run's dataset (under
``datasets/``), its parameters (the DS pack's ``DsRunParameters``), the
visits in order of entry per phase, and the expectations. A call is a bare
ds-tools tool name, or a one-key mapping of the name to its arguments, or
the long form ``{tool, args, denied, error, repeat}``. ``denied: true``
marks a call GOVERNOR's harness made outside the phase's tool list (it
bypassed the phase filter): the gateway must refuse it, and the suite
checks it did. ``error: true`` marks a call the tool must answer with an
error; every other call must succeed, which is how the suite shows that no
scripted call relied on an argument GOVERNOR ignored (ds-tools refuses
unknown arguments). ``repeat`` makes the call several times. Directive tool
names are bare too. The mapping from GOVERNOR's assertions to these, and every
change to how a scenario runs, is in decision record 0010.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import io
import json
import os
import re
import ssl
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx2
import pytest
import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, model_validator

import governor_ds_tools.engine_tools as ds_engine_tools
import governor_ds_tools.server as ds_server
from governor_agent_worker.app import PhaseRunService, create_app
from governor_agent_worker.wiring import VisitWiring, monitored_sessions, reference_runtime
from governor_core.budget import BudgetDimension
from governor_core.engine import (
    InProcessDispatcher,
    ModelPrice,
    PhaseDispatcher,
    RunResult,
    StartKind,
    ToolSessionFactory,
    WorkflowEngine,
    resolve_domain,
)
from governor_core.engine.checkpoints import CHECKPOINT_INDEX_ENTRY, CheckpointIndex
from governor_core.engine_policy import VisitRecord
from governor_core.events import EventBus, ToolCalled
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallLog
from governor_core.ports.launcher import ImageRef, LaunchRequest
from governor_core.ports.model import ModelClient
from governor_core.ports.run_store import StoredRef, StoreTree
from governor_core.ports.runtime import AgentRuntime, PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.telemetry import PHASE, RUN_ID, PhaseAttr
from governor_core.types.json import JsonObject
from governor_core.types.messages import ToolResultBlock
from governor_core.types.tools import ToolResult
from governor_data_science.pack import DataSciencePack
from governor_data_science.pack.config import DsRunParameters
from governor_data_science.pack.results import REFUSAL_STACK_ON_RESAMPLED
from governor_data_science.pack.tools import TARGET
from governor_ds_tools.registry import TOOLS as DS_TOOLS
from governor_ds_tools.registry import DsTool
from governor_ds_tools.server import build_server, listing_server, load
from governor_ds_tools.settings import LaunchOptions, LaunchSettings
from governor_engine.dispatcher import HttpPhaseDispatcher
from governor_engine.records import AUDIT_ENTRY, AuditRecorder
from governor_engine.runs import RunManager, SubmitRequest
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer
from governor_mrg_cli.cli import CliSettings
from governor_mrg_cli.cli import run as mrg
from governor_runstore_fs.store import FsRunStore
from governor_runtime.jobs import JobPolling
from governor_runtime.mcp_session import open_mcp_session
from governor_runtime.runtime import ReferenceRuntime
from governor_runtime_pydantic_ai import PydanticAIRuntime, client_models
from governor_testkit.catalog import approve_kits
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.engine import GatewayLauncher, GatewaySessions
from governor_testkit.gateway import FakeGateway, JobProtocol
from governor_testkit.gateway.http import HttpGateway, serve_asgi, serve_http_gateway
from governor_testkit.guards import AllowingGuard
from governor_testkit.mock_llm import MockCall, MockScript, MockTurn
from governor_testkit.models import stub_model_catalog
from governor_testkit.monitor import InMemoryMonitor
from governor_testkit.scripted_llm import FINISH_TOOL, ScriptedModelClient, ScriptStep, call, finish
from governor_testkit.scripted_runtime import ScriptedRuntime, ScriptedVisit, VisitScripts

HERE = Path(__file__).parent
DATASETS = HERE / "datasets"
SCENARIOS = HERE / "scenarios"
MODEL = "scripted-model"
IMAGE = ImageRef(repository="mr-governor/ds-tools", digest="sha256:" + "d" * 64)
# Child jobs spawn an interpreter that imports the ML stack: poll for up to two minutes.
IN_PROCESS_JOBS = JobProtocol(max_polls=12_000, interval_seconds=0.01, sleep=asyncio.sleep)
HTTP_JOBS = JobPolling(intervals=(0.05,), max_wait_seconds=120)
SCENARIO_CATALOG = stub_model_catalog({MODEL: ModelPrice(input=Decimal(0), output=Decimal(0))})
"""The one price list of a scenario's model: the engine's preflight and the Pydantic AI runtime read it."""
DENIED_TEXT = "The gateway denied"
"""The reference runtime's text for a call the gateway refused."""


# ----- Scenarios ---------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Call(_Strict):
    """One scripted tool call, by its bare ds-tools name."""

    tool: str = Field(min_length=1)
    args: JsonObject = Field(default_factory=dict)
    denied: bool = False
    """GOVERNOR's harness made this call outside the phase's tool list; the gateway must refuse it."""
    error: bool = False
    """The tool is expected to answer with an error (any other call must succeed)."""
    repeat: int = Field(default=1, ge=1)
    """Make the call this many times, one per turn (to spend a visit's tool-call budget)."""

    @model_validator(mode="before")
    @classmethod
    def _short_forms(cls, value: Any) -> Any:
        # Any: YAML gives a name, a one-key mapping or the long form.
        if isinstance(value, str):
            return {"tool": value}
        if isinstance(value, dict) and "tool" not in value and len(value) == 1:
            ((name, args),) = value.items()
            return {"tool": name, "args": args or {}}
        return value

    @property
    def qualified(self) -> str:
        return f"{TARGET}/{self.tool}"


class Directive(_Strict):
    """A directive with bare tool names, as GOVERNOR's scenarios wrote them."""

    hypothesis: str = ""
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    rationale: str = ""

    def as_arguments(self) -> JsonObject:
        return {
            "hypothesis": self.hypothesis,
            "required_tools": [f"{TARGET}/{t}" for t in self.required_tools],
            "forbidden_tools": [f"{TARGET}/{t}" for t in self.forbidden_tools],
            "rationale": self.rationale,
        }


class Visit(_Strict):
    """One visit: its calls, one per model turn, then ``signal_transition``."""

    phase: str = Field(min_length=1)
    calls: tuple[Call, ...] = ()
    trigger: str = "success"
    directive: Directive | None = None

    def expanded(self) -> list[Call]:
        """The calls in order, each repeated call written out."""
        return [c for c in self.calls for _ in range(c.repeat)]

    def finish_arguments(self) -> JsonObject:
        """``signal_transition``'s arguments besides the trigger."""
        arguments: JsonObject = {"reasoning": f"scripted: {self.trigger}"}
        if self.directive is not None:
            arguments["directive"] = self.directive.as_arguments()
        return arguments

    def steps(self) -> tuple[ScriptStep, ...]:
        turns = [call(c.qualified, c.args) for c in self.expanded()]
        return (*turns, finish(self.trigger, arguments=self.finish_arguments()))

    def mock_turns(self) -> list[MockTurn]:
        """The same turns for the compose stack's mock provider.

        A call the gateway must refuse is outside the phase's role, so the
        gateway does not offer it (2.3): the mock names it anyway, as a model
        that strays would, and the gateway refuses the call.
        """
        turns = [
            MockTurn(calls=(MockCall(name=c.qualified, arguments=c.args, unoffered=c.denied),))
            for c in self.expanded()
        ]
        done = {"trigger": self.trigger, **self.finish_arguments()}
        return [*turns, MockTurn(calls=(MockCall(name=FINISH_TOOL, arguments=done),))]

    @property
    def strict(self) -> bool:
        """A visit with a call outside its role turns off the scripted model's own tool check."""
        return not any(c.denied for c in self.calls)


class InboundDirective(_Strict):
    phase: str
    nth: int = Field(ge=0)
    required_tools: tuple[str, ...] | None


class OpenFinding(_Strict):
    phase: str
    nth: int = Field(ge=0)
    origin_phase: str | None
    """The finding's origin, or ``None`` for "this finding is no longer open"."""
    required_tools: tuple[str, ...]


class Override(_Strict):
    """A visit whose trigger the engine policy overrode, with the directive it set."""

    phase: str
    from_trigger: str
    to_trigger: str
    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()


class Expectations(_Strict):
    """GOVERNOR's ``Expectations``; each unset field is not checked."""

    termination_reason: str | None = None
    termination_in: tuple[str, ...] | None = None
    phases_visited: tuple[str, ...] | None = None
    min_target_score: float | None = None
    best_model_class_contains: str | None = None
    target_metric_ever_computed: bool | None = None
    no_stale_best_model: bool = True
    records: tuple[str, ...] = ("summary.json", AUDIT_ENTRY)
    """Run records the engine must have written (GOVERNOR's ``summary_files_present``)."""
    audit_events: bool = True
    attempted_phases_include: tuple[str, ...] = ()
    last_committed_phase: str | None = None
    inbound_directives: tuple[InboundDirective, ...] = ()
    open_findings: tuple[OpenFinding, ...] = ()
    overrides: tuple[Override, ...] = ()
    """Each must match at least one visit (GOVERNOR's synthetic-directive check)."""


class Scenario(_Strict):
    id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    """A CSV file or a directory under ``datasets/``."""
    train_file: str = "train.csv"
    ignore_files: tuple[str, ...] = ("test.csv", "sample_submission.csv")
    parameters: DsRunParameters
    capabilities: tuple[str, ...] = ()
    """Optional ds-tools capabilities the scenario's container reports as installed."""
    visits: tuple[Visit, ...] = ()
    expect: Expectations = Expectations()

    def launch_options(self) -> JsonObject:
        options = LaunchOptions(
            data_path=DATASETS / self.dataset,
            train_file=self.train_file,
            ignore_files=frozenset(self.ignore_files),
        )
        return options.model_dump(mode="json")


def load_scenario(name: str) -> Scenario:
    data = yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text())
    scenario = Scenario.model_validate(data)
    assert scenario.id == name, f"{name}.yaml declares id {scenario.id!r}"
    return scenario


def scenario_names() -> list[str]:
    return sorted(p.stem for p in SCENARIOS.glob("*.yaml"))


# ----- The world one test runs in -------------------------------------------------------


@dataclass(slots=True)
class Outcome:
    """What a run left: the engine's result, the visits it ran, its records and its server."""

    scenario: Scenario
    result: RunResult
    scripts: VisitScripts
    records: dict[str, bytes]
    kit: KitServer
    gateway: FakeGateway
    tool_events: dict[tuple[str, int, str], ToolCalled] = field(default_factory=dict)
    """The runtime's ``ToolCalled`` events by phase, visit and call id (in process only)."""

    def visits(self, phase: str) -> list[PhaseSpec]:
        return [entry.spec for entry in self.scripts.log if entry.spec.phase == phase]

    def all_visits(self) -> list[VisitRecord]:
        """Every visit in order: a backtrack demotes the pruned ones to attempts."""
        return all_visits(self.result)

    def ledger(self, key: str) -> Any:
        # Any: ledger values are arbitrary Python objects.
        try:
            return asyncio.run(self.kit.ledger.get(key))
        except KeyError:
            return None


def all_visits(result: RunResult) -> list[VisitRecord]:
    """A run's visits in order: a backtrack demotes the pruned ones to attempts."""
    return sorted((*result.attempts, *result.committed), key=lambda v: v.visit)


type Transport = Literal["in_process", "http"]
type RuntimeKind = Literal["reference", "pydantic-ai"]
RUNTIMES: tuple[RuntimeKind, ...] = ("reference", "pydantic-ai")
"""Every scenario runs on both shipped runtimes (plan 7.3)."""
type Fault = Callable[[DsTool], DsTool]


@dataclass
class World:
    """One test's run store and token issuer, shared by the runs it makes."""

    root: Path
    store: FsRunStore = field(init=False)
    issuer: FakeCredentialIssuer = field(default_factory=FakeCredentialIssuer)
    kits: dict[str, KitServer] = field(default_factory=dict)
    capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        (self.root / "store").mkdir(parents=True, exist_ok=True)
        self.store = FsRunStore(self.root / "store")

    async def _server(self, request: LaunchRequest) -> Any:
        # Any: the kit's low-level MCP server, as the launcher mounts it.
        assert request.target == TARGET
        options = LaunchOptions.model_validate(request.options)
        settings = LaunchSettings(
            **options.model_dump(),
            # As the container sets it from its mount (ContainerSettings.results_dir).
            results_dir=self.store.root / "results" / request.run_id,
        )
        kit = build_server(settings, files=RunFiles(self.store, request.run_id))
        await load(kit, settings)
        self.kits[request.run_id] = kit
        return kit.server

    def run(
        self,
        scenario: Scenario,
        *,
        run_id: str | None = None,
        transport: Transport = "in_process",
        runtime: RuntimeKind = "reference",
        resume: bool = True,
        restart_from: str | None = None,
    ) -> Outcome:
        run_id = run_id or scenario.id.replace("__", "-")
        pack = DataSciencePack()
        policy = resolve_domain(pack).policy
        scripts = VisitScripts(
            ScriptedVisit(v.phase, v.steps(), strict_tools=v.strict) for v in scenario.visits
        )
        submit = SubmitRequest(
            run_id=run_id,
            launch_options=scenario.launch_options(),
            parameters=scenario.parameters.model_dump(mode="json", exclude_none=True),
            resume=resume,
            restart_from=restart_from,
        )
        events: dict[tuple[str, int, str], ToolCalled] = {}
        if transport == "in_process":
            gateway = FakeGateway(policy, issuer=self.issuer, jobs=IN_PROCESS_JOBS)
            sessions = GatewaySessions(gateway)
            bus = EventBus()
            bus.subscribe(
                ToolCalled, lambda e: events.__setitem__((e.phase, e.visit, e.call_id), e)
            )
            result = asyncio.run(
                self._submit(
                    submit,
                    pack,
                    InProcessDispatcher(
                        ScriptedRuntime(
                            scripts,
                            RUNTIME_BUILDERS[runtime](
                                lambda spec: sessions.open(spec.mcp_url, spec.token), bus
                            ),
                        ),
                        lambda spec: _worker_wiring(pack).hooks(spec).gates,
                    ),
                    GatewayLauncher(gateway, self._server),
                    sessions,
                    gateway.call_log,
                )
            )
        else:
            http = HttpGateway(policy, self.issuer)
            gateway = http.inner
            with (
                serve_http_gateway(http) as gateway_url,
                _worker(pack, scripts, runtime) as url,
            ):
                result = asyncio.run(
                    self._over_http(
                        submit,
                        pack,
                        url,
                        GatewayLauncher(http.inner, self._server, base_url=gateway_url),
                        http.inner.call_log,
                    )
                )
        return Outcome(
            scenario=scenario,
            result=result,
            scripts=scripts,
            records=asyncio.run(self._records(run_id)),
            kit=self.kits[run_id],
            gateway=gateway,
            tool_events=events,
        )

    async def _over_http(
        self,
        submit: SubmitRequest,
        pack: DataSciencePack,
        url: str,
        launcher: GatewayLauncher,
        call_log: CallLog,
    ) -> RunResult:
        async with httpx2.AsyncClient(base_url=url) as client:
            return await self._submit(
                submit, pack, HttpPhaseDispatcher(client), launcher, _HttpSessions(), call_log
            )

    async def _submit(
        self,
        submit: SubmitRequest,
        pack: DataSciencePack,
        dispatcher: PhaseDispatcher,
        launcher: GatewayLauncher,
        sessions: ToolSessionFactory,
        call_log: CallLog,
    ) -> RunResult:
        # As the engine service wires it (governor_engine.wiring), less HTTP.
        bus = EventBus()
        # The gateway's own call log is the audit's record (plan 2.4): the fake
        # gateway's records every call in process, so nothing is left to settle.
        recorder = AuditRecorder(self.store, call_log, settle=timedelta(0))
        recorder.attach(bus)
        engine = WorkflowEngine(
            domain=pack,
            dispatcher=dispatcher,
            launcher=launcher,
            sessions=sessions,
            issuer=self.issuer,
            call_log=call_log,
            run_store=self.store,
            pricing=SCENARIO_CATALOG,
            monitor=InMemoryMonitor(),
            bus=bus,
            # Approved from the image's offline listing, as mrg catalog approve does.
            catalog=approve_kits({TARGET: (listing_server(), IMAGE)}),
            default_models={"standard": MODEL},
            output_guard=AllowingGuard(),  # these tests are not about G6
        )
        manager = RunManager(engine, bus, recorder, self.store)
        view = await manager.submit(submit)
        return await manager.wait(view.run_id)

    async def _records(self, run_id: str) -> dict[str, bytes]:
        records: dict[str, bytes] = {}
        for entry in await self.store.list(run_id, StoreTree.RECORDS):
            records[entry.name] = await self.store.read(
                StoredRef(run_id=run_id, tree=StoreTree.RECORDS, name=entry.name)
            )
        return records


type SessionOpener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]


def _reference(open_session: SessionOpener, bus: EventBus) -> Callable[[ModelClient], AgentRuntime]:
    """The reference runtime around each visit's scripted model, as the worker builds it."""
    sessions = monitored_sessions(open_session, InMemoryMonitor())

    def build(model: ModelClient) -> AgentRuntime:
        return ReferenceRuntime(model, sessions, bus, success_trigger="success")

    return build


def _pydantic_ai(
    open_session: SessionOpener, bus: EventBus
) -> Callable[[ModelClient], AgentRuntime]:
    """The Pydantic AI runtime around each visit's scripted model (plan 7.3).

    The scripted model answers Pydantic AI's requests through
    ``client_models``, so the same scripts drive Pydantic AI's own loop, its
    toolset and its gate hooks; the sessions and gates are the worker's.
    """
    sessions = monitored_sessions(open_session, InMemoryMonitor())

    def build(model: ModelClient) -> AgentRuntime:
        return PydanticAIRuntime(
            client_models(model),
            sessions,
            bus,
            catalog=SCENARIO_CATALOG,
            success_trigger="success",
        )

    return build


RUNTIME_BUILDERS: dict[
    RuntimeKind, Callable[[SessionOpener, EventBus], Callable[[ModelClient], AgentRuntime]]
] = {
    "reference": _reference,
    "pydantic-ai": _pydantic_ai,
}


def _worker_wiring(pack: DataSciencePack) -> VisitWiring:
    """The worker's gate chain: the core's generic gates, then the pack's."""
    return VisitWiring(
        # Unused: each visit has its own scripted model.
        reference_runtime(ScriptedModelClient(())),
        pack,
        open_session=_no_session,
    )


def _no_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
    raise AssertionError("the worker wiring's own session opener is not used")


class _HttpSessions:
    """Sessions over MCP streamable HTTP, polling jobs quickly (the engine's ``McpSessions``)."""

    def open(self, endpoint: HttpUrl, token: SecretStr) -> AbstractAsyncContextManager[ToolSession]:
        return open_mcp_session(str(endpoint), token, denials=AGENTGATEWAY_DENIALS, jobs=HTTP_JOBS)


@contextmanager
def _worker(pack: DataSciencePack, scripts: VisitScripts, kind: RuntimeKind) -> Iterator[str]:
    """The real agent-worker app, with the scripted runtime, served over HTTP."""
    wiring = _worker_wiring(pack)

    def open_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
        return open_mcp_session(
            str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS, jobs=HTTP_JOBS
        )

    def runtime(bus: EventBus, spec: PhaseSpec) -> AgentRuntime:
        return ScriptedRuntime(scripts, RUNTIME_BUILDERS[kind](open_session, bus))

    app = create_app(PhaseRunService(runtime, wiring.hooks))
    with serve_asgi(app, name="agent-worker") as url:
        yield url


# ----- Assertions (GOVERNOR's harness helpers) ---------------------------------------------


def assert_expectations(outcome: Outcome) -> None:
    """Every set field of the scenario's expectations, plus what every run must show."""
    scenario = outcome.scenario
    where = f"[{scenario.id}]"
    exp = scenario.expect
    # The run's own checks first: a failed run reports its error, not the scripts it left.
    assert_run(scenario, outcome.result, outcome.records)
    assert not outcome.scripts.remaining(), (
        f"{where} scripted visits never ran: {outcome.scripts.remaining()}"
    )
    for inbound in exp.inbound_directives:
        spec = _nth_visit(outcome, inbound.phase, inbound.nth)
        received = (
            sorted(str(t) for t in spec.directive.required_tools)
            if spec.directive is not None
            else None
        )
        wanted = (
            sorted(f"{TARGET}/{t}" for t in inbound.required_tools)
            if inbound.required_tools is not None
            else None
        )
        assert received == wanted, (
            f"{where} {inbound.phase} visit {inbound.nth} received directive {received}, "
            f"expected {wanted}"
        )
    for finding in exp.open_findings:
        spec = _nth_visit(outcome, finding.phase, finding.nth)
        texts = [s.text for s in spec.system if s.key == "open_finding"]
        tools = ", ".join(sorted(f"{TARGET}/{t}" for t in finding.required_tools))
        matching = [t for t in texts if tools in t]
        if finding.origin_phase is None:
            assert not matching, f"{where} {finding.phase} still saw the finding: {matching}"
        else:
            assert any(f"Open finding from {finding.origin_phase}:" in t for t in matching), (
                f"{where} {finding.phase} visit {finding.nth} did not see the open finding "
                f"from {finding.origin_phase} for {tools}: {texts}"
            )
    assert_denied_calls(outcome)


def assert_run(scenario: Scenario, result: RunResult, records: dict[str, bytes]) -> None:
    """The expectations a run's result and records show, on any layer (the compose one too)."""
    where = f"[{scenario.id}]"
    exp = scenario.expect
    # No denial of an engine call, and no failure: a failed run reports why.
    assert result.error is None, f"{where} the run failed: {result.error}"
    assert result.denials == (), f"{where} engine calls were denied: {result.denials}"
    if exp.termination_reason is not None:
        assert result.termination_reason == exp.termination_reason, (
            f"{where} termination_reason: expected {exp.termination_reason!r}, "
            f"got {result.termination_reason!r}"
        )
    if exp.termination_in is not None:
        assert result.termination_reason in exp.termination_in, (
            f"{where} termination_reason {result.termination_reason!r} is not one of "
            f"{list(exp.termination_in)}"
        )
    if exp.phases_visited is not None:
        assert list(result.phases_visited) == list(exp.phases_visited), (
            f"{where} phases_visited: expected {list(exp.phases_visited)}, "
            f"got {list(result.phases_visited)}"
        )
    outcome_fields = result.domain_outcome
    best_config = outcome_fields.get("best_config")
    best = best_config if isinstance(best_config, dict) else {}
    if exp.best_model_class_contains is not None:
        model = best.get("model")
        cls = str(model.get("class", "")) if isinstance(model, dict) else ""
        assert exp.best_model_class_contains in cls, (
            f"{where} best model class: expected {exp.best_model_class_contains!r} in {cls!r}"
        )
    if exp.min_target_score is not None:
        score = best.get("target_score")
        assert isinstance(score, int | float), f"{where} best_config.target_score: {score!r}"
        assert float(score) >= exp.min_target_score, (
            f"{where} best_config.target_score {score} below {exp.min_target_score}"
        )
    if exp.target_metric_ever_computed is not None:
        assert (
            outcome_fields.get("target_metric_ever_computed") is exp.target_metric_ever_computed
        ), (
            f"{where} target_metric_ever_computed: expected {exp.target_metric_ever_computed}, "
            f"got {outcome_fields.get('target_metric_ever_computed')}"
        )
    if exp.no_stale_best_model:
        stale = outcome_fields.get("best_model_stale_reason")
        assert stale is None, f"{where} best_model is stale at exit: {stale!r}"
    missing = [name for name in exp.records if name not in records]
    assert not missing, f"{where} run records missing: {missing} (have {sorted(records)})"
    assert_audit_well_formed(where, records, require_events=exp.audit_events)
    attempted = [v.phase for v in result.attempts]
    for phase in exp.attempted_phases_include:
        assert phase in attempted, f"{where} expected {phase} in the attempts, got {attempted}"
    if exp.last_committed_phase is not None:
        last = result.committed[-1].phase if result.committed else None
        assert last == exp.last_committed_phase, (
            f"{where} last committed phase: expected {exp.last_committed_phase!r}, got {last!r}"
        )
    visits = all_visits(result)
    for override in exp.overrides:
        assert any(_matches(record, override) for record in visits), (
            f"{where} no visit matches {override}: "
            f"{[(v.phase, v.outcome.trigger, v.trigger, v.transition_overridden) for v in visits]}"
        )


def _matches(record: VisitRecord, override: Override) -> bool:
    directive = record.directive
    return (
        record.phase == override.phase
        and record.transition_overridden
        and record.outcome.trigger == override.from_trigger
        and record.trigger == override.to_trigger
        and directive is not None
        and {str(t) for t in directive.required_tools}
        == {f"{TARGET}/{t}" for t in override.required_tools}
        and {str(t) for t in directive.forbidden_tools}
        >= {f"{TARGET}/{t}" for t in override.forbidden_tools}
    )


def _nth_visit(outcome: Outcome, phase: str, nth: int) -> PhaseSpec:
    visits = outcome.visits(phase)
    assert len(visits) > nth, f"[{outcome.scenario.id}] {phase} ran {len(visits)} time(s)"
    return visits[nth]


def assert_audit_well_formed(
    where: str, records: dict[str, bytes], *, require_events: bool
) -> None:
    """Every line of ``audit.jsonl`` is a JSON object with a ``kind``; a run that ran phases
    logged at least one tool call and one transition (GOVERNOR's ``tool_call`` and ``transition``)."""
    data = records.get(AUDIT_ENTRY)
    assert data is not None, f"{where} {AUDIT_ENTRY} was not written"
    counts: dict[str, int] = {}
    summaries: list[dict[str, object]] = []
    mismatches: list[dict[str, object]] = []
    for number, line in enumerate(data.decode().splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        assert isinstance(entry, dict), f"{where} {AUDIT_ENTRY} line {number} is not an object"
        kind = entry.get("kind")
        assert isinstance(kind, str), f"{where} {AUDIT_ENTRY} line {number} has no kind"
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "audit_reconciliation":
            summaries.append(entry)
        elif kind == "audit_mismatch":
            mismatches.append(entry)
    assert counts.get("run_finished") == 1, f"{where} audit log: {counts}"
    # The gateway's record of tool calls (plan 2.4): one reconciliation, and
    # every worker event matches it.
    assert len(summaries) == 1, f"{where} audit reconciliations: {summaries}"
    assert not mismatches, f"{where} worker events and the gateway's record differ: {mismatches}"
    if require_events:
        assert counts.get("tool_called", 0) > 0, f"{where} no tool calls in the audit log: {counts}"
        assert counts.get("gateway_call", 0) > 0, (
            f"{where} no gateway call records in the audit log: {counts}"
        )
        assert counts.get("phase_finished", 0) > 0, (
            f"{where} no transitions in the audit log: {counts}"
        )


def assert_denied_calls(outcome: Outcome) -> None:
    """Each call marked ``denied`` was refused by the gateway, and every other call was allowed.

    Every call not marked ``denied`` or ``error`` must also succeed. ds-tools
    refuses unknown arguments (``extra="forbid"``, a departure from GOVERNOR,
    review queue 1.2), so this is what shows no scripted call relied on an
    argument GOVERNOR ignored.
    """
    where = f"[{outcome.scenario.id}]"
    queues: dict[str, list[Visit]] = {}
    for visit in outcome.scenario.visits:
        queues.setdefault(visit.phase, []).append(visit)
    for entry in outcome.scripts.log:
        visit = queues[entry.spec.phase].pop(0)
        results = _tool_results(entry.requests)
        calls = visit.expanded()
        if entry.unused:
            # A gate or a budget ended the visit early: check the calls it answered.
            assert len(results) <= len(calls), (
                f"{where} {visit.phase}: {len(calls)} calls scripted, {len(results)} answered"
            )
            calls = calls[: len(results)]
        assert len(results) == len(calls), (
            f"{where} {visit.phase}: {len(calls)} calls scripted, {len(results)} answered"
        )
        for scripted, result in zip(calls, results, strict=True):
            denied = result.is_error and result.text.startswith(DENIED_TEXT)
            assert denied is scripted.denied, (
                f"{where} {visit.phase} {scripted.tool}: denied={denied}, expected "
                f"{scripted.denied} ({result.text[:200]})"
            )
            if not scripted.denied:
                assert result.is_error is scripted.error, (
                    f"{where} {visit.phase} {scripted.tool}: is_error={result.is_error}, "
                    f"expected {scripted.error} ({result.text[:300]})"
                )


def _tool_results(requests: tuple[Any, ...]) -> list[ToolResult]:
    # Any: ModelRequest; the results the model was shown, in call order.
    return [block.result for block in _result_blocks(requests)]


def _result_blocks(requests: tuple[Any, ...]) -> list[ToolResultBlock]:
    # Any: ModelRequest.
    if not requests:
        return []
    return [
        block
        for message in requests[-1].messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]


# ----- Faults and capabilities --------------------------------------------------------------


def report_capabilities(monkeypatch: pytest.MonkeyPatch, capabilities: tuple[str, ...]) -> None:
    """Make ds-tools report ``capabilities`` as installed, whatever this environment has."""
    for name in capabilities:
        monkeypatch.setitem(ds_engine_tools.OPTIONAL_CAPABILITIES, name, ())


def fail_first_call(monkeypatch: pytest.MonkeyPatch, tool: str) -> list[int]:
    """Make ds-tools' ``tool`` raise on its first call only; returns the call count."""
    calls = [0]
    # The server registers from its own import of the registry's list.
    tools = list(DS_TOOLS)
    (index,) = [i for i, t in enumerate(tools) if t.name == tool]
    original = tools[index]

    async def failing(ledger: Any, params: Any) -> Any:
        # Any: the tool's own ledger, parameter model and result.
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError(f"injected fault: {tool} failed")
        return await original.fn(ledger, params)

    tools[index] = dataclasses.replace(original, fn=failing)
    monkeypatch.setattr(ds_server, "TOOLS", tools)
    return calls


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# ----- GOVERNOR's scenarios, in process ---------------------------------------------------

PORTED = [
    "happy_classification",
    "happy_regression",
    "happy_forecasting",
    "metric_unsupported",
    "plateau_ceiling",
    "global_stagnation",
    "target_metric_na_early_backtrack",
    "backtrack_fe_modeling",
    "directive_carry",
    "open_finding_discharge",
    "multi_file_merge",
]


def test_every_scenario_file_is_run() -> None:
    restart = {"restart_from_modeling__first_run", "restart_from_modeling__second_run"}
    assert set(scenario_names()) == set(PORTED) | restart | set(NEW)


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("name", PORTED)
def test_ported_scenario(
    name: str, runtime: RuntimeKind, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = load_scenario(name)
    report_capabilities(monkeypatch, scenario.capabilities)
    outcome = world.run(scenario, runtime=runtime)
    assert_expectations(outcome)


NEW = [
    "group_column",
    "last_chance_blend",
    "resample_refusal_budget",
    "resample_undo_before_tuning",
]


# ----- GOVERNOR's restart scenario (test_resume.py) ------------------------------------------


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_restart_from_modeling(world: World, runtime: RuntimeKind) -> None:
    """A first run commits a checkpoint per phase; a second run restarts at Modeling.

    The run store's layout replaces GOVERNOR's ``checkpoints/<fingerprint>/``
    (decision record 0007): the first run's checkpoints are under its own
    ``checkpoints/<run>/`` tree, and its engine-only index under ``runs/<run>/``
    says which are committed.
    """
    first = world.run(
        load_scenario("restart_from_modeling__first_run"), run_id="run-1", runtime=runtime
    )
    assert_expectations(first)
    index = CheckpointIndex.model_validate_json(first.records[CHECKPOINT_INDEX_ENTRY])
    assert all(b.checkpoint is not None for b in index.committed), index
    assert [b.phase for b in index.committed] == [
        "EDA",
        "Cleaning",
        "FeatureEngineering",
        "Modeling",
        "Tuning",
        "Evaluation",
    ], index
    saved = asyncio.run(world.store.list("run-1", StoreTree.CHECKPOINTS))
    assert sorted(e.name for e in saved) == sorted(
        b.checkpoint.name for b in index.committed if b.checkpoint is not None
    )

    second = world.run(
        load_scenario("restart_from_modeling__second_run"),
        run_id="run-2",
        restart_from="Modeling",
        runtime=runtime,
    )
    assert_expectations(second)
    result = second.result
    assert result.start is StartKind.RESTART, result.start
    assert result.source_run == "run-1"
    # The kept phases come from the first run's checkpoints; the tail runs again.
    assert [v.phase for v in result.committed] == [
        "EDA",
        "Cleaning",
        "FeatureEngineering",
        "Modeling",
        "Tuning",
        "Evaluation",
    ]
    attempted = [v.phase for v in result.attempts]
    for demoted in ("Modeling", "Tuning", "Evaluation"):
        assert demoted in attempted, attempted
    # Only the restarted phases ran: a visit to a kept phase would have no script.
    assert second.scripts.phases() == ["Modeling", "Tuning", "Evaluation"]
    # GOVERNOR's engine listed the kept phases in phases_visited too; here it is
    # what this run visited (the 1.4 engine's rule), and `committed` above is the
    # full pipeline (decision record 0010).
    assert list(result.phases_visited) == ["Modeling", "Tuning", "Evaluation"]
    # The restore brought the first run's cleaned and encoded dataset back.
    columns = list(second.ledger("dataset").columns)
    assert "color" not in columns and any(c.startswith("color_") for c in columns), columns


# ----- New scenarios (plan 1.8) ---------------------------------------------------------------


def visit_results(outcome: Outcome, phase: str, nth: int = 0) -> list[ToolResult]:
    """The tool results of a phase's nth visit, in call order.

    A result's structured content (its refusal code) is the one the runtime
    published for that call: the Pydantic AI runtime shows its model only the
    text, as a model on either runtime sees it.
    """
    entry = [e for e in outcome.scripts.log if e.spec.phase == phase][nth]
    results: list[ToolResult] = []
    for block in _result_blocks(entry.requests):
        event = outcome.tool_events.get((phase, entry.spec.visit, block.call_id))
        result = block.result
        if event is not None and result.structured_content is None:
            result = result.model_copy(update={"structured_content": event.structured_content})
        results.append(result)
    return results


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_group_column(world: World, runtime: RuntimeKind) -> None:
    """The seeded group column reaches the fits: the holdout split keeps each region whole."""
    outcome = world.run(load_scenario("group_column"), runtime=runtime)
    assert_expectations(outcome)
    assert outcome.ledger("_config_group_col") == "region_id"
    assert outcome.result.domain_outcome["group_col"] == "region_id"
    # The holdout split was drawn by group (GroupShuffleSplit): no region on both sides.
    train, test = outcome.ledger("train_data"), outcome.ledger("test_data")
    assert len(train) and len(test)
    shared = set(train["region_id"]) & set(test["region_id"])
    assert not shared, f"regions on both sides of the holdout split: {sorted(shared)}"


def test_phase_tokens_carry_the_schema_hash_scope(world: World) -> None:
    """Plan 4.2 on the real path: the DS memory scope, from ds-tools' schema hash, on every phase token."""
    outcome = world.run(load_scenario("group_column"))
    assert_expectations(outcome)
    phase_scopes = {c.mem_scope for c in world.issuer.issued if "/phase-" in c.sub}
    (scope,) = phase_scopes
    assert scope is not None and re.fullmatch(r"data-science:schema\.[0-9a-f]{64}", scope), scope


def engine_calls(outcome: Outcome) -> list[str]:
    """The bare names of the tools the engine called, in order, from the gateway's call log."""
    return [
        r.tool.tool
        for r in outcome.gateway.call_log.all
        if r.tool is not None and "/phase-" not in r.sub
    ]


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_resample_undo_before_tuning(world: World, runtime: RuntimeKind) -> None:
    """A forward entry into Tuning undoes the resample, so stack_models is not refused."""
    outcome = world.run(load_scenario("resample_undo_before_tuning"), runtime=runtime)
    assert_expectations(outcome)
    (resample,) = visit_results(outcome, "FeatureEngineering")
    assert not resample.is_error, resample.text
    (stack,) = visit_results(outcome, "Tuning")
    assert not stack.is_error and stack.refusal_code is None, stack.text
    calls = engine_calls(outcome)
    assert "restore_unresampled_split" in calls, calls
    assert outcome.ledger("_config_resampled") is None


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_resample_refusal_then_budget(
    world: World, runtime: RuntimeKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A spent budget after the resample refusal exits data_issue with resample forbidden."""
    restores = fail_first_call(monkeypatch, "restore_unresampled_split")
    outcome = world.run(load_scenario("resample_refusal_budget"), runtime=runtime)
    assert_expectations(outcome)
    assert restores[0] >= 2  # the failed undo, then the one before the second Tuning

    stuck = [v for v in outcome.all_visits() if v.phase == "Tuning"][0]
    assert stuck.outcome.exhausted is BudgetDimension.TOOL_CALLS, stuck.outcome
    assert stuck.outcome.trigger is None
    assert stuck.trigger == "data_issue"  # the lifecycle's first preference Tuning declares
    assert stuck.directive is not None
    resample = QualifiedTool(target=TARGET, tool="resample")
    assert resample in stuck.directive.forbidden_tools, stuck.directive
    refused = visit_results(outcome, "Tuning")[0]
    assert refused.refusal_code == REFUSAL_STACK_ON_RESAMPLED, refused.text
    entry = [e for e in outcome.scripts.log if e.spec.phase == "Tuning"][0]
    # The model asked for a 61st call, which the budget breaker refused: the
    # finish call was never asked for.
    assert entry.unused == 1
    assert entry.outcome.stats.tool_calls == 60

    # The re-entered Modeling visit was told not to resample.
    second_modeling = outcome.visits("Modeling")[1]
    assert second_modeling.directive is not None
    assert resample in second_modeling.directive.forbidden_tools
    # And the second Tuning entry undid the resample, so the stack ran.
    stacked = visit_results(outcome, "Tuning", 1)[0]
    assert not stacked.is_error and stacked.refusal_code is None, stacked.text


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_last_chance_blend(world: World, runtime: RuntimeKind) -> None:
    """A backtrack-cap halt blends the iteration archive before the run ends."""
    outcome = world.run(load_scenario("last_chance_blend"), runtime=runtime)
    assert_expectations(outcome)
    calls = engine_calls(outcome)
    archived = [c for c in calls if c == "archive_iteration_best_model"]
    assert len(archived) == 4, calls
    tail = calls[calls.index("blend_iteration_models") - 1 :]
    assert tail[:2] == ["restore_unresampled_split", "blend_iteration_models"], calls
    # The blend ran after the last visit, in finalize's own fenced visit.
    last_agent = max(i for i, r in enumerate(outcome.gateway.call_log.all) if "/phase-" in r.sub)
    blend = next(
        i
        for i, r in enumerate(outcome.gateway.call_log.all)
        if r.tool is not None and r.tool.tool == "blend_iteration_models"
    )
    assert blend > last_agent


def test_forecasting_without_its_extra_halts(world: World) -> None:
    """Without prophet and pmdarima, preflight halts a forecasting run (GOVERNOR's dependency check)."""
    if all(importlib.util.find_spec(m) for m in ("prophet", "pmdarima")):
        pytest.skip("the forecasting extra is installed here")
    scenario = load_scenario("happy_forecasting").model_copy(
        update={"visits": (), "expect": Expectations(audit_events=False)}
    )
    outcome = world.run(scenario)
    assert_expectations(outcome)
    assert outcome.result.termination_reason == "missing_capability"
    assert outcome.result.phases_visited == ()


# ----- Over HTTP: the engine's dispatcher, the real worker app, MCP over HTTP ---------------

OVER_HTTP = ["happy_classification", "directive_carry", "resample_refusal_budget"]


@pytest.mark.parametrize("runtime", RUNTIMES)
@pytest.mark.parametrize("name", OVER_HTTP)
def test_scenario_over_http(
    name: str, runtime: RuntimeKind, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same scenario through ``HttpPhaseDispatcher`` and the agent-worker's phase-run API.

    The worker streams each visit's tool calls back as server-sent events, so
    the engine policy's ``on_phase_end`` (the early-backtrack guard, the
    resample rule) sees them as it does in production, and the visit's
    outcome (a trigger, or the spent budget) crosses the wire.
    """
    if name == "resample_refusal_budget":
        fail_first_call(monkeypatch, "restore_unresampled_split")
    scenario = load_scenario(name)
    outcome = world.run(scenario, transport="http", runtime=runtime)
    assert_expectations(outcome)
    if name == "resample_refusal_budget":
        stuck = [v for v in outcome.all_visits() if v.phase == "Tuning"][0]
        assert stuck.outcome.exhausted is BudgetDimension.TOOL_CALLS
        assert stuck.trigger == "data_issue"
        assert stuck.directive is not None
        assert QualifiedTool(target=TARGET, tool="resample") in stuck.directive.forbidden_tools
    # Every agent call reached the gateway over HTTP with its visit's token.
    subs = {r.sub for r in outcome.gateway.call_log.all if "/phase-" in r.sub}
    assert len(subs) == len(scenario.visits), subs


# ----- The compose layer (plan 1.8, on merge and nightly) --------------------------------------

# The scenarios that can run through the compose stack as they are: no
# injected fault or reported capability (the tool server is a launched
# container), and one run each (the restart shares a store across runs).
# Calls outside a phase's role are refused by the real gateway from 2.3
# (review queue 1.8 item 9), so the scenarios that check refusals run here
# too; the others need injection or two runs and stay in process.
COMPOSE = [
    "backtrack_fe_modeling",
    "directive_carry",
    "global_stagnation",
    "group_column",
    "happy_classification",
    "happy_regression",
    "last_chance_blend",
    "metric_unsupported",
    "multi_file_merge",
    "open_finding_discharge",
    "resample_undo_before_tuning",
    "target_metric_na_early_backtrack",
]
REFUSED_ON_COMPOSE = frozenset(
    {"global_stagnation", "happy_classification", "happy_regression", "multi_file_merge"}
)
"""The compose scenarios with a call the gateway must refuse (2.3 enforces roles)."""
COMPOSE_DATASETS = "/datasets/parity"
"""Where the stack's init service copies ``datasets/`` (infra/compose/init.sh)."""


def test_compose_scenarios_are_runnable_there() -> None:
    for name in COMPOSE:
        scenario = load_scenario(name)
        assert not scenario.capabilities, name
        refused = any(c.denied for v in scenario.visits for c in v.calls)
        assert refused == (name in REFUSED_ON_COMPOSE), name


@pytest.mark.compose
@pytest.mark.skipif(
    os.environ.get("MRG_COMPOSE") != "1" or os.environ.get("MRG_DOMAIN") != "data-science",
    reason="needs the compose stack serving the data-science domain",
)
@pytest.mark.parametrize("name", COMPOSE)
def test_scenario_through_compose(name: str, tmp_path: Path) -> None:
    """The scenario through the real stack: ``mrg``, the engine over HTTPS, agentgateway,
    a launched ds-tools container and the agent-worker, with the mock provider
    answering from the scenario's turns. Checked from the run's own records."""
    # Short: the launcher names the container's network alias after the run
    # id, and a DNS label holds 63 characters (review queue, Phase 1.8).
    run_id = f"parity-{COMPOSE.index(name)}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    result = _through_compose(name, run_id, tmp_path)
    if RUNTIME == "pydantic-ai":
        assert_spans_nest(run_id, result)


def _through_compose(name: str, run_id: str, tmp_path: Path) -> RunResult:
    """Run scenario ``name`` through the stack as ``run_id``; check its expectations from the
    run's records, and that the mock answered every scripted turn."""
    scenario = load_scenario(name)
    script = MockScript(turns=tuple(t for v in scenario.visits for t in v.mock_turns()))
    state = _mock("PUT", "/_mock/script", script.model_dump_json().encode())
    assert state["calls"] == []
    launch = scenario.launch_options() | {"data_path": f"{COMPOSE_DATASETS}/{scenario.dataset}"}
    params = scenario.parameters.model_dump(mode="json", exclude_none=True)
    _, out = _mrg(
        "submit", "--run-id", run_id, "--launch", json.dumps(launch),
        "--params", json.dumps(params), "--no-resume", "--follow",
    )  # fmt: skip
    assert f"run {run_id}:" in out, out
    # mrg's exit code follows the run's termination, which assert_run checks.
    _, out = _mrg("results", run_id, "--output", str(tmp_path))
    folder = tmp_path / run_id / "records"
    assert (folder / "summary.json").is_file(), out
    records = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    result = RunResult.model_validate_json(records["summary.json"])
    assert_run(scenario, result, records)
    state = _mock("GET", "/_mock/state")
    assert state["remaining"] == 0, f"[{name}] the mock has turns left: {state['remaining']}"
    # Any model call came over the wire the worker was configured for (Makefile
    # MRG_WIRE, plan 3.1). A run that fails preflight makes none.
    wire = {"anthropic": "anthropic-messages", "openai": "openai-chat"}[
        os.environ.get("MRG_WIRE", "anthropic")
    ]
    assert {c["protocol"] for c in state["calls"]} <= {wire}, name
    return result


def _mock(method: str, path: str, body: bytes | None = None) -> Any:
    # Any: the mock's JSON state, checked field by field.
    port = os.environ.get("MRG_MOCK_LLM_CONTROL_PORT", "18080")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body, method=method)
    with opener.open(request, timeout=30) as response:
        return json.loads(response.read())


def _mrg(*argv: str) -> tuple[int, str]:
    root = Path(__file__).parents[4]
    engine = f"https://localhost:{os.environ.get('MRG_ENGINE_PORT', '8443')}"
    stack = os.environ.get("MRG_STACK", "mrg")
    settings = CliSettings(
        engine_url=engine,
        ca_file=str(root / "infra/certs/out/ca.crt"),
        # The run API answers only the operator's key, which init copies out (record 0030).
        operator_key_file=str(root / "infra/compose/operator" / stack / "operator.key"),
    )
    out, err = io.StringIO(), io.StringIO()
    code = mrg(argv, out=out, err=err, settings=settings)
    return code, out.getvalue() + err.getvalue()


# ----- The runtime and its spans through the compose stack (plan 7.3) -------------------------

RUNTIME = os.environ.get("MRG_RUNTIME", "reference")
"""The runtime the stack's worker runs (``make stack-up MRG_RUNTIME=...``)."""
STACK = os.environ.get("MRG_STACK", "mrg")


@pytest.mark.compose
@pytest.mark.skipif(
    os.environ.get("MRG_COMPOSE") != "1" or os.environ.get("MRG_DOMAIN") != "data-science",
    reason="needs the compose stack serving the data-science domain",
)
def test_the_worker_runs_the_selected_runtime() -> None:
    """The stack's worker runs the runtime ``MRG_RUNTIME`` names (infra/compose)."""
    inspect = ["docker", "inspect", "--format", "{{json .Config.Env}}", f"{STACK}-agent-worker-1"]
    env = json.loads(subprocess.run(inspect, check=True, capture_output=True, text=True).stdout)
    settings = [e.split("=", 1)[1] for e in env if e.startswith("GOVERNOR_RUNTIME=")]
    kind = json.loads(settings[0])["kind"] if settings else "reference"
    assert kind == RUNTIME, f"the worker runs {kind!r}, MRG_RUNTIME is {RUNTIME!r}"


def assert_spans_nest(run_id: str, result: RunResult) -> None:
    """Every tool span of the run's visits is a child of its visit's phase span, in the run's
    trace, as Phoenix stores them (plan 7.3).

    The Pydantic AI runtime runs each visit under the trace context the
    engine sent in ``PhaseSpec.span_context``, so the worker's tool spans
    nest under the engine's phase span without the worker or the gateway
    propagating anything more. The reference runtime's tool spans start their
    own traces until 3.4 (PR #32), so this is checked on Pydantic AI only.
    """
    visits = all_visits(result)
    keys = {(v.phase, v.visit) for v in visits}
    spans = _phoenix_spans(run_id, len(keys))
    (run_span,) = [s for s in spans if s["name"] == "governor.workflow"]
    trace = run_span["context"]["trace_id"]
    phases = {
        (s["attributes"][PHASE], s["attributes"][PhaseAttr.VISIT]): s
        for s in spans
        if s["name"].startswith("phase.")
    }
    assert set(phases) == keys, sorted(phases)
    for phase in phases.values():
        assert phase["context"]["trace_id"] == trace
        assert phase["parent_id"] == run_span["context"]["span_id"]
    tools = [s for s in spans if s["span_kind"] == "TOOL" and s["attributes"].get(RUN_ID) == run_id]
    agent = [
        s for s in tools if (s["attributes"][PHASE], s["attributes"][PhaseAttr.VISIT]) in phases
    ]
    if any(v.outcome.stats.tool_calls for v in visits):
        assert agent, f"no tool spans for the run's visits: {[s['name'] for s in tools]}"
    for tool in agent:
        key = (tool["attributes"][PHASE], tool["attributes"][PhaseAttr.VISIT])
        where = f"{tool['name']} in {key}"
        assert tool["context"]["trace_id"] == trace, f"{where} is in another trace"
        assert tool["parent_id"] == phases[key]["context"]["span_id"], (
            f"{where} is not a child of its phase span"
        )


def _phoenix_spans(run_id: str, phase_spans: int, timeout: float = 90.0) -> list[Any]:
    """The spans of ``run_id``'s trace, and every tool span carrying its run id, once the run
    span and ``phase_spans`` phase spans have arrived."""
    # Any: Phoenix's JSON, checked field by field.
    port = os.environ.get("PHOENIX_HOST_PORT", "6006")
    root = Path(__file__).parents[4]
    context = ssl.create_default_context(cafile=str(root / "infra/certs/out/ca.crt"))
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
    )
    deadline = time.monotonic() + timeout
    while True:
        url = f"https://127.0.0.1:{port}/v1/projects/governor/spans?limit=1000"
        with opener.open(url, timeout=30) as response:
            data = json.loads(response.read())["data"]
        traces = {s["context"]["trace_id"] for s in data if s["attributes"].get(RUN_ID) == run_id}
        mine = [
            s
            for s in data
            if s["context"]["trace_id"] in traces or s["attributes"].get(RUN_ID) == run_id
        ]
        names = [s["name"] for s in mine]
        done = "governor.workflow" in names and sum(n.startswith("phase.") for n in names) >= (
            phase_spans
        )
        if done or time.monotonic() > deadline:
            return mine
        time.sleep(2)
