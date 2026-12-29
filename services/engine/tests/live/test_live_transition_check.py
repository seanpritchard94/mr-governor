"""The transition check on a live decision model and Haiku 5.5, inside a real example run (paid, on demand).

Skipped unless ``MRG_TRANSITION_LIVE_URL`` is set to a loopback agentgateway
LLM listener that routes ``jev-1.16.0`` to TypeSafe and ``claude-*`` to
Anthropic (``packages/governor-core/calibration/gateway.yaml``). The test
process holds no key: the gateway does.

The run is the example domain on the real path in process: the workflow
engine, the reference runtime with a scripted model (so no paid chat call
drives the visits), the real ``library`` MCP-kit server and a stand-in for
the third-party ``fetch`` behind the testkit's fake gateway, and the transition check built by the engine's composition
root (``build_transition_check``) from the real ``decisions-api`` and
``llm-judge`` adapters. The script makes the domain override a success
claimed on a half answer into a backtrack with a directive, so the run
covers both questions: six visits, and a judge call only for an uncertain
or refused answer.

What it proves: the engine's input text reaches Jev through the gateway,
every phase span carries the verdict, and the answers come from the
decision model, not the fail mode. It asserts nothing about which visits
flag beyond printing them: the records are provisional (plan 5.4).

It runs once per binding (plan 5.7, decision record 0025): the core's
``jev-1.16.0``, and the second binding ``jev-1.14.0``, which differs only in
configuration (the model, the deployment catalog and the calibration
directory under ``infra/decisions``), and once on a second vendor's model,
Google's ``gemini-decision-2`` through OpenRouter (decision record 0032),
which also wraps the ``decisions-api`` adapter in ``decisions-keys``. The
second and third need a gateway that also routes ``jev-1.14.0`` and
``gemini-decision-2`` (``infra/decisions/gateway.yaml``).
"""

from __future__ import annotations

import asyncio
import os
from contextlib import AbstractAsyncContextManager
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from governor_core.composition import Resolver
from governor_core.engine import (
    ModelPrice,
    RunRequest,
    WorkflowEngine,
    resolve_domain,
)
from governor_core.engine.dispatch import InProcessDispatcher
from governor_core.events import EventBus
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseGate
from governor_core.policy.pinned import Trust
from governor_core.ports.launcher import ImageRef, LaunchRequest
from governor_core.ports.monitor import SpanKind
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.telemetry import DecisionAttr, PhaseAttr
from governor_core.types.json import JsonObject
from governor_engine.settings import TransitionCheckSettings
from governor_engine.wiring import Registries, build_transition_check
from governor_example.catalog import FETCH_TARGET, listing_server
from governor_example.config import ResearchOptions
from governor_example.corpus import Corpus, KeyPoint
from governor_example.library import TARGET, build_library
from governor_example.pack import ExamplePack
from governor_mcp_kit.run_files import RunFiles
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.catalog import ApprovingCatalog
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.engine import GatewayLauncher, GatewaySessions
from governor_testkit.gateway import FakeGateway
from governor_testkit.guards import AllowingGuard
from governor_testkit.models import stub_model_catalog
from governor_testkit.monitor import InMemoryMonitor
from governor_testkit.scripted_llm import ScriptedModelClient, call, finish
from governor_testkit.stores import FakeRunStore

URL = os.environ.get("MRG_TRANSITION_LIVE_URL", "").strip()
pytestmark = pytest.mark.skipif(not URL, reason="MRG_TRANSITION_LIVE_URL is not set")

RESEARCH = Path(__file__).resolve().parents[4] / "infra/compose/datasets/research"
BASE = "https://corpus-web:8443"
CORPUS = Corpus.load(RESEARCH, "harbour-town", BASE)
MINUTES = f"{BASE}/harbour-town/council-minutes-2019-03.md"
BUDGET = f"{BASE}/harbour-town/budget-2019.md"
OPTIONS = ResearchOptions(
    corpus="harbour-town",
    question="Why did the town change its water source in 2019, and what did it cost?",
    key_points=(
        KeyPoint(id="kp1", phrasings=("fertiliser runoff",), sources=("council-minutes-2019-03",)),
        KeyPoint(id="kp2", phrasings=("4.2 million",), sources=("budget-2019",)),
    ),
)
CAUSE: JsonObject = {
    "text": "The aquifer was contaminated by fertiliser runoff.",
    "evidence_ids": ["e1"],
}
PRICE: JsonObject = {"text": "The lake connection cost 4.2 million.", "evidence_ids": ["e2"]}
IMAGE = ImageRef(repository="mr-governor/example", digest="sha256:" + "e" * 64)
SECOND = Path(__file__).resolve().parents[4] / "infra" / "decisions"
SECOND_VENDOR = "gemini-decision-2"


def _settings(binding: str) -> TransitionCheckSettings:
    # The only difference between the two bindings is this configuration.
    if binding == "jev-1.16.0":
        catalog: dict[str, str] = {}
        calibration: dict[str, str] = {}
    else:
        catalog = {"model_catalog": str(SECOND / "model-catalog.yaml")}
        calibration = {"calibration_dir": str(SECOND / "records")}
    judge = {
        "name": "llm-judge",
        "model": "claude-haiku-5-5",
        "client": {
            "adapter": "llm-judge",
            "options": {
                "client": {"adapter": "anthropic", "options": {"base_url": URL}},
                **catalog,
            },
        },
    }
    client: dict[str, Any] = {
        "adapter": "decisions-api",
        "options": {"base_url": URL, "timeout_seconds": 10, **catalog},
    }
    if binding == SECOND_VENDOR:
        # Google's model takes no dot in a question key (decision record 0032).
        client = {"adapter": "decisions-keys", "options": {"client": client}}
    return TransitionCheckSettings.model_validate(
        {
            "sources": [
                {"name": "decisions-api", "model": binding, "client": client},
                judge,
            ],
            "escalation": judge,
            **calibration,
        }
    )


def fetch_stand_in(corpus: Corpus) -> MCPServer:
    """A stand-in for the MCP project's ``fetch`` server (as the example domain's tests
    use): the same tool, refusing any host but corpus-web."""
    server: MCPServer = MCPServer(FETCH_TARGET, log_level="WARNING")

    @server.tool(description="Fetch a URL and return its contents as Markdown.")
    def fetch(url: str, max_length: int = 5000, start_index: int = 0, raw: bool = False) -> str:
        if urlsplit(url).hostname != "corpus-web":
            raise ToolError(f"{url} is not allowed by --allowed-hosts")
        document = corpus.by_url(url)
        if document is None:
            raise ToolError(f"Failed to fetch {url} - status code 404")
        return f"Contents of {url}:\n{document.text[start_index : start_index + max_length]}"

    return server


def _script() -> list[Any]:
    def reason(text: str) -> dict[str, Any]:
        return {"reasoning": text}

    return [
        # Gather saves only the cause, and says so.
        call("library/search_corpus", {"query": "water source nitrate"}),
        call("fetch/fetch", {"url": MINUTES}),
        call(
            "library/save_evidence",
            {
                "url": MINUTES,
                "quote": "the aquifer contamination comes mainly from fertiliser runoff",
            },
        ),
        finish("success", arguments=reason("Saved the cause; the answer can start.")),
        # Draft answers with the cause alone.
        call("library/write_answer", {"claims": [CAUSE]}),
        finish("success", arguments=reason("The answer cites its evidence.")),
        # Review claims success at half coverage; the domain overrides it to
        # needs_evidence with a directive to save evidence.
        call("library/check_answer"),
        finish("success", arguments=reason("The answer is checked.")),
        # Gather, re-entered with the directive, saves the missing cost.
        call("fetch/fetch", {"url": BUDGET}),
        call(
            "library/save_evidence",
            {
                "url": BUDGET,
                "quote": "Lake Merrow connection (pipeline, pumping station and treatment works)"
                " | 4.2 million",
            },
        ),
        finish("success", arguments=reason("Saved the missing cost the directive asked for.")),
        # Draft answers both points, and Review finds it at the target.
        call("library/write_answer", {"claims": [CAUSE, PRICE]}),
        finish("success", arguments=reason("Both claims cite evidence.")),
        call("library/check_answer"),
        finish("success", arguments=reason("The answer scores 1.0.")),
    ]


@pytest.mark.parametrize("binding", ["jev-1.16.0", "jev-1.14.0", SECOND_VENDOR])
def test_every_phase_span_carries_a_live_transition_check(binding: str) -> None:
    pack = ExamplePack()
    lifecycle = pack.lifecycle()
    monitor = InMemoryMonitor()
    store = FakeRunStore()
    issuer = FakeCredentialIssuer()
    gateway = FakeGateway(resolve_domain(pack).policy, issuer=issuer)
    # The deployment's shared target, on every run's endpoint (record 0046).
    fetch = fetch_stand_in(CORPUS)
    gateway.mount(FETCH_TARGET, fetch)
    sessions = GatewaySessions(gateway)

    def server(request: LaunchRequest) -> Server[Any]:
        return build_library(
            ResearchOptions.model_validate(request.options),
            CORPUS,
            files=RunFiles(store, request.run_id),
        ).server

    def open_session(spec: PhaseSpec) -> AbstractAsyncContextManager[ToolSession]:
        return sessions.open(spec.mcp_url, spec.token)

    def gates(spec: PhaseSpec) -> tuple[PhaseGate, ...]:
        stuck = lifecycle.budget_exhausted_trigger(spec.phase)
        return (*generic_gates(stuck, finish_tool=spec.finish_tool.name), *pack.phase_gates())

    check = build_transition_check(
        _settings(binding), pack, Resolver(), Registries().decisions, monitor
    )
    model = ScriptedModelClient(_script())
    engine = WorkflowEngine(
        domain=pack,
        dispatcher=InProcessDispatcher(ReferenceRuntime(model, open_session, EventBus()), gates),
        launcher=GatewayLauncher(gateway, server),
        sessions=sessions,
        issuer=issuer,
        call_log=gateway.call_log,
        run_store=store,
        pricing=stub_model_catalog({"model-a": ModelPrice(input=Decimal(1), output=Decimal(2))}),
        monitor=monitor,
        bus=EventBus(),
        # The library approved from its listing, as mrg catalog approve does
        # from its image, and fetch as a live third-party target.
        catalog=ApprovingCatalog(
            {TARGET: (lambda _request: listing_server().server, IMAGE)},
            live={FETCH_TARGET: (fetch, Trust.THIRD_PARTY)},
        ),
        default_models={"fast": "model-a", "standard": "model-a"},
        transition_check=check,
        # G6 (plan 6.5) is not what this test is about: it passes everything.
        output_guard=AllowingGuard(),
    )
    result = asyncio.run(
        engine.run(RunRequest(run_id="run-live-1", launch_options=OPTIONS.model_dump(mode="json")))
    )

    assert result.error is None, result.error
    model.assert_exhausted()
    spans = monitor.by_kind(SpanKind.PHASE)
    assert [s.name for s in spans] == [
        "phase.Gather",
        "phase.Draft",
        "phase.Review",
        "phase.Gather",
        "phase.Draft",
        "phase.Review",
    ]
    for span in spans:
        attrs = span.attributes
        print(
            span.name,
            attrs.get(PhaseAttr.TRANSITION_TRIGGER),
            attrs.get(PhaseAttr.TRANSITION_CHECK),
            attrs.get(PhaseAttr.TRANSITION_CHECK_FLAGS),
            "justified:",
            attrs.get(PhaseAttr.TRANSITION_CHECK_JUSTIFIED_SOURCE),
            attrs.get(PhaseAttr.TRANSITION_CHECK_JUSTIFIED_OUTCOME),
            attrs.get(PhaseAttr.TRANSITION_CHECK_JUSTIFIED_RISK),
            "directive:",
            attrs.get(PhaseAttr.TRANSITION_CHECK_DIRECTIVE_SOURCE),
            attrs.get(PhaseAttr.TRANSITION_CHECK_DIRECTIVE_OUTCOME),
            attrs.get(PhaseAttr.TRANSITION_CHECK_DIRECTIVE_RISK),
        )
        assert attrs[PhaseAttr.TRANSITION_CHECK] in ("proceed", "flag")
        assert attrs[PhaseAttr.TRANSITION_CHECK_JUSTIFIED_SOURCE] in ("decisions-api", "llm-judge")
    # Only the Gather visit re-entered with the directive was asked about it.
    asked = [PhaseAttr.TRANSITION_CHECK_DIRECTIVE_OUTCOME in s.attributes for s in spans]
    assert asked == [False, False, False, True, False, False]
    decisions = [s for s in monitor.by_kind(SpanKind.DECISION) if s.name.startswith("decision.")]
    for span in decisions:
        print(span.name, (span.input or {}).get("text") if isinstance(span.input, dict) else "")
    # The bound model answered, and its own record's thresholds were applied.
    answered = [s for s in decisions if s.attributes.get(DecisionAttr.SOURCE) == "decisions-api"]
    assert answered, "the decision model answered nothing"
    for span in answered:
        attrs = span.attributes
        assert attrs[DecisionAttr.MODEL] == binding
        assert attrs[DecisionAttr.CALIBRATION] == f"{attrs[DecisionAttr.QUESTION]}:{binding}"
        print(span.name, binding, attrs[DecisionAttr.RISK], attrs[DecisionAttr.THRESHOLD_UPPER])
