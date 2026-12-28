"""Example runs on the real path, in process.

The workflow engine runs the pack; each visit runs on the reference runtime
with a scripted model, the core's generic gates and the pack's gate; the
``notes`` server is a real MCP-kit server, launched per run behind the
testkit's fake gateway, which enforces the roles the engine compiled. What
this does not prove: the containers, the real gateway and a live model
(compose, plan 1.7, and live runs from 2.6).

The tests that take ``any_world`` run twice: once on the scripted model,
and once on the real ``llm-anthropic`` adapter over HTTP against the mock
provider (plan 3.6), answering from the same script, so the model adapter's
wire translation runs on the real path too. With no gateway in between, the
test's HTTP client attaches the mock's dummy provider key itself, the part
the gateway's LLM listener plays in the stack.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

import httpx2
import pytest
from mcp.server import Server

from governor_core.engine import (
    LOOP_GUARD,
    TERMINAL_SUCCESS,
    ModelPrice,
    RunRequest,
    RunResult,
    StartKind,
    WorkflowEngine,
    resolve_domain,
)
from governor_core.engine.dispatch import InProcessDispatcher
from governor_core.engine_policy import VisitRecord
from governor_core.events import EventBus, ToolCalled
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseGate
from governor_core.ports.launcher import ImageRef, LaunchRequest
from governor_core.ports.model import ModelClient
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.json import JsonObject
from governor_example.config import LaunchOptions
from governor_example.memory import memory_scope
from governor_example.pack import ExamplePack
from governor_example.tools import (
    ADD_NOTE,
    TARGET,
    TARGET_SCORE_KEY,
    build_server,
    fingerprint,
    listing_server,
)
from governor_llm_anthropic.client import AnthropicMessagesClient
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.server import KitServer
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.catalog import approve_kits
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.engine import GatewayLauncher, GatewaySessions
from governor_testkit.events import EventSink
from governor_testkit.gateway import FakeGateway
from governor_testkit.guards import AllowingGuard
from governor_testkit.mock_llm import MockLlm, MockScript, mock_turns, serve_provider
from governor_testkit.models import stub_model_catalog
from governor_testkit.monitor import InMemoryMonitor
from governor_testkit.scripted_llm import ScriptedModelClient, ScriptStep, call, finish
from governor_testkit.stores import FakeRunStore

FACTS = ("The moon pulls the sea.", "Tides come twice a day.")
OPTIONS = LaunchOptions(topic="Tides", facts=FACTS)
FULL_DRAFT = "The moon pulls the sea. Tides come twice a day."
HALF_DRAFT = "The moon pulls the sea."
IMAGE = ImageRef(repository="mr-governor/example", digest="sha256:" + "e" * 64)
SCRIPTED_MODEL = "model-a"
CATALOG_MODEL = "claude-haiku-4-5"
"""A model ``llm-anthropic``'s catalog prices, for runs through the mock provider."""
MOCK_KEY = "mock-provider-key"


class Script(Protocol):
    """What a test checks of the model's script afterwards (both models have it)."""

    @property
    def remaining(self) -> int: ...

    def assert_exhausted(self) -> None: ...


@asynccontextmanager
async def scripted(script: Iterable[ScriptStep]) -> AsyncIterator[tuple[ModelClient, Script, str]]:
    model = ScriptedModelClient(script)
    yield model, model, SCRIPTED_MODEL


@asynccontextmanager
async def through_mock_provider(
    script: Iterable[ScriptStep],
) -> AsyncIterator[tuple[ModelClient, Script, str]]:
    mock = MockLlm(api_key=MOCK_KEY)
    mock.load(MockScript(turns=mock_turns(script)))
    with serve_provider(mock) as url:
        # The gateway's part: attach the provider key (the worker holds none).
        async with httpx2.AsyncClient(headers={"x-api-key": MOCK_KEY}, timeout=30) as http:
            yield AnthropicMessagesClient(url, http), mock, CATALOG_MODEL
    assert all(c.had_provider_key and not c.had_caller_token for c in mock.state().calls)


@dataclass
class World:
    """One test's shared store, issuer and events, and the servers each run launched.

    ``provider`` picks the model: the scripted model, or the real adapter
    against the mock provider.
    """

    store: FakeRunStore = field(default_factory=FakeRunStore)
    issuer: FakeCredentialIssuer = field(default_factory=FakeCredentialIssuer)
    bus: EventBus = field(default_factory=EventBus)
    kits: dict[str, KitServer] = field(default_factory=dict)
    specs: list[PhaseSpec] = field(default_factory=list)
    provider: str = "scripted"

    def __post_init__(self) -> None:
        self.sink = EventSink.attached(self.bus)

    def server(self, request: LaunchRequest) -> Server[Any]:
        assert request.target == TARGET
        kit = build_server(
            LaunchOptions.model_validate(request.options),
            files=RunFiles(self.store, request.run_id),
        )
        self.kits[request.run_id] = kit
        return kit.server

    def run(
        self,
        script: Iterable[ScriptStep],
        *,
        run_id: str = "run-1",
        options: LaunchOptions = OPTIONS,
        **request: Any,
    ) -> tuple[RunResult, Script]:
        models = through_mock_provider if self.provider == "mock-provider" else scripted

        async def go() -> tuple[RunResult, Script]:
            async with models(script) as (model, check, model_id):
                return await self._run(model, model_id, run_id, options, **request), check

        return asyncio.run(go())

    async def _run(
        self,
        model: ModelClient,
        model_id: str,
        run_id: str,
        options: LaunchOptions,
        **request: Any,
    ) -> RunResult:
        pack = ExamplePack()
        lifecycle = pack.lifecycle()
        gateway = FakeGateway(resolve_domain(pack).policy, issuer=self.issuer)
        sessions = GatewaySessions(gateway)
        specs = self.specs

        def open_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
            specs.append(spec)
            return sessions.open(spec.mcp_url, spec.token)

        def gates(spec: PhaseSpec) -> tuple[PhaseGate, ...]:
            # As the agent-worker composes them (governor_agent_worker.wiring).
            stuck = lifecycle.budget_exhausted_trigger(spec.phase)
            return (
                *generic_gates(stuck, finish_tool=spec.finish_tool.name),
                *pack.phase_gates(),
            )

        # The runtime's own bus: the dispatcher's tap reports its calls to the engine.
        runtime = ReferenceRuntime(model, open_session, EventBus())
        engine = WorkflowEngine(
            domain=pack,
            dispatcher=InProcessDispatcher(runtime, gates),
            launcher=GatewayLauncher(gateway, self.server),
            sessions=sessions,
            issuer=self.issuer,
            call_log=gateway.call_log,
            run_store=self.store,
            pricing=stub_model_catalog({model_id: ModelPrice(input=Decimal(1), output=Decimal(2))}),
            monitor=InMemoryMonitor(),
            bus=self.bus,
            # Approved from the image's offline listing, as mrg catalog approve does.
            catalog=approve_kits({TARGET: (listing_server(), IMAGE)}),
            default_models={"standard": model_id},
            output_guard=AllowingGuard(),  # these tests are not about G6
        )
        return await engine.run(
            RunRequest(run_id=run_id, launch_options=options.model_dump(mode="json"), **request)
        )


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture(params=["scripted", "mock-provider"])
def any_world(request: pytest.FixtureRequest) -> World:
    return World(provider=request.param)


def collect(*facts: int) -> list[ScriptStep]:
    """A Collect visit that notes ``facts`` and finishes."""
    notes: list[tuple[str, JsonObject]] = [
        ("notes/add_note", {"fact": i, "text": FACTS[i]}) for i in facts
    ]
    steps: list[ScriptStep] = [call("notes/list_facts")]
    if notes:
        steps.append(call(notes[0][0], notes[0][1], *notes[1:]))
    return [*steps, finish("success")]


def write(draft: str, trigger: str = "success") -> list[ScriptStep]:
    """A Write visit that drafts, scores and finishes with ``trigger``."""
    return [
        call("notes/write_draft", {"text": draft}),
        call("notes/score_draft"),
        finish(trigger),
    ]


def all_visits(result: RunResult) -> list[VisitRecord]:
    """Every visit in order: a backtrack demotes the pruned ones to attempts."""
    return sorted((*result.attempts, *result.committed), key=lambda v: v.visit)


def visits(result: RunResult) -> list[tuple[str, str]]:
    return [(v.phase, v.trigger) for v in all_visits(result)]


def test_a_run_collects_writes_and_reaches_the_target(any_world: World) -> None:
    result, model = any_world.run([*collect(0, 1), *write(FULL_DRAFT)])

    model.assert_exhausted()
    assert result.error is None
    assert result.termination_reason == TERMINAL_SUCCESS
    assert visits(result) == [("Collect", "success"), ("Write", "success")]
    assert result.fingerprint is not None
    assert result.domain_outcome == {
        "notes": 2,
        "has_draft": True,
        "score": 1.0,
        "best_visit_score": 1.0,
        "target_score": 0.75,
        "reached_target": True,
    }
    assert result.committed[1].score == 1.0
    assert result.denials == ()


def test_the_engine_seeds_the_run_and_prompts_with_the_profile(world: World) -> None:
    world.run([*collect(0, 1), *write(FULL_DRAFT)])

    kit = world.kits["run-1"]
    assert asyncio.run(kit.ledger.get(TARGET_SCORE_KEY)) == 0.75
    first = world.specs[0]
    text = "\n".join(section.text for section in first.system)
    assert "Collect phase" in text
    keys = {section.key: section for section in first.system}
    assert keys["target_score"].source == "instruction"
    assert keys["topic"].source == "tool_result"
    assert keys["topic"].text == "Tides"


def test_phase_tokens_carry_the_memory_policys_scope(world: World) -> None:
    """Plan 4.2 on the real path: preflight's scope reaches every phase token's ``mem_scope``."""
    world.run([*collect(0, 1), *write(FULL_DRAFT)])

    expected = memory_scope("Tides", fingerprint(OPTIONS)).claim("example")
    claims = [world.issuer.claims(spec.token) for spec in world.specs]
    assert claims and all(c is not None and c.mem_scope == expected for c in claims)


def test_the_gate_backtracks_when_there_are_no_notes(any_world: World) -> None:
    world = any_world
    script = [
        *collect(),  # no notes
        call("notes/write_draft", {"text": FULL_DRAFT}),  # refused: the gate exits
        *collect(0, 1),
        *write(FULL_DRAFT),
    ]
    result, model = world.run(script)

    model.assert_exhausted()
    assert result.termination_reason == TERMINAL_SUCCESS
    assert visits(result) == [
        ("Collect", "success"),
        ("Write", "below_threshold"),
        ("Collect", "success"),
        ("Write", "success"),
    ]
    bounced = all_visits(result)[1]
    assert bounced.outcome.exited_by == "example.no-notes"
    assert bounced.directive is not None
    assert bounced.directive.required_tools == {ADD_NOTE}
    # The directive binds the Collect visit it re-enters.
    assert world.specs[2].phase == "Collect"
    assert world.specs[2].directive == bounced.directive
    refused = [e for e in world.sink.of_type(ToolCalled) if e.refusal_code == "no_notes"]
    assert [e.tool for e in refused] == ["notes/write_draft"]


def test_the_policy_overrides_a_success_under_the_target(any_world: World) -> None:
    world = any_world
    script = [*collect(0), *write(HALF_DRAFT), *collect(1), *write(FULL_DRAFT)]
    result, model = world.run(script)

    model.assert_exhausted()
    assert visits(result) == [
        ("Collect", "success"),
        ("Write", "below_threshold"),
        ("Collect", "success"),
        ("Write", "success"),
    ]
    overridden = all_visits(result)[1]
    assert overridden.outcome.trigger == "success"
    assert overridden.transition_overridden
    assert overridden.score == 0.5
    assert overridden.directive is not None
    assert overridden.directive.required_tools == {ADD_NOTE}
    assert result.domain_outcome["best_visit_score"] == 1.0


def test_preflight_halts_a_run_with_no_facts(world: World) -> None:
    result, model = world.run([], options=LaunchOptions(topic="Nothing"))

    assert result.termination_reason == "no_facts"
    assert result.detail == {"topic": "Nothing"}
    assert result.committed == ()
    assert model.remaining == 0


def test_repeated_low_scores_end_at_the_backtrack_cap(world: World) -> None:
    # max_backtracks is 2: the third Write -> Collect backtrack is refused.
    script = [*collect(0), *write(HALF_DRAFT)]
    for _ in range(2):
        script += [*collect(0), *write(HALF_DRAFT)]
    result, model = world.run(script)

    model.assert_exhausted()
    assert result.termination_reason == LOOP_GUARD
    assert result.detail == {"from": "Write", "to": "Collect"}
    assert result.backtracks == 2
    assert result.domain_outcome["reached_target"] is False


def test_a_restart_restores_the_notes_and_keeps_the_new_seed(world: World) -> None:
    first, _ = world.run([*collect(0, 1), *write(FULL_DRAFT)], run_id="run-1")
    assert first.termination_reason == TERMINAL_SUCCESS

    # The restart loads the boundary before Write: the notes come back, the
    # seeded target is the new run's own.
    second, model = world.run(
        [call("notes/list_notes"), *write(FULL_DRAFT)], run_id="run-2", restart_from="Write"
    )

    model.assert_exhausted()
    assert second.start is StartKind.RESTART
    assert second.source_run == "run-1"
    assert second.termination_reason == TERMINAL_SUCCESS
    assert [v.phase for v in second.committed][-1] == "Write"
    kit = world.kits["run-2"]
    assert asyncio.run(kit.ledger.get("notes")) == {"0": FACTS[0], "1": FACTS[1]}
    listed = [e for e in world.sink.of_type(ToolCalled) if e.tool == "notes/list_notes"]
    assert listed[-1].run_id == "run-2"
    assert listed[-1].structured_content is not None
    assert listed[-1].structured_content["notes"] == {"0": FACTS[0], "1": FACTS[1]}
