"""Shared fixtures: a phase spec, a fake gateway serving the sample server, a runtime."""

from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.events import EventBus
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseGate, PhaseHooks
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.messages import Section, Source
from governor_runtime.finish import finish_tool_spec
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.credentials import TokenClaims
from governor_testkit.events import EventSink
from governor_testkit.gateway import FakeGateway
from governor_testkit.sample_server import SAMPLE_TARGET, sample_server
from governor_testkit.scripted_llm import ScriptedModelClient, ScriptStep

RUN = "run-1"
ROLE = "contract.agent"
ECHO = "contract/echo"
FAIL = "contract/fail"
SLOW = "contract/slow"
SECRET = "contract/secret"
TRIGGERS = ("success", "data_issue", "below_threshold")
GRANTED = frozenset(QualifiedTool.parse(n) for n in (ECHO, FAIL, SLOW, "contract/get_job_status"))


def _make_spec(**changes: object) -> PhaseSpec:
    fields: dict[str, object] = {
        "run_id": RUN,
        "phase": "Work",
        "visit": 0,
        "system": (
            Section(text="You are in the Work phase.", source=Source.INSTRUCTION, key="frame"),
            Section(text="Dataset notes.", source=Source.README, key="readme"),
        ),
        "mcp_url": HttpUrl(f"http://gateway.invalid/runs/{RUN}/mcp"),
        "token": SecretStr("unused"),
        "model_tier": "standard",
        "model": "test-model",
        "triggers": TRIGGERS,
        "finish_tool": finish_tool_spec(TRIGGERS),
    }
    fields.update(changes)
    return PhaseSpec.model_validate(fields)


def claims(run_id: str = RUN) -> TokenClaims:
    return TokenClaims(
        sub="visit-1",
        jti="jti-1",
        run_id=run_id,
        role=ROLE,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )


@pytest.fixture
def gateway() -> FakeGateway:
    role = Role(name=ROLE, kind=RoleKind.AGENT, tools=GRANTED)
    policy = PolicyModel(roles={ROLE: role}, catalog=GRANTED | {QualifiedTool.parse(SECRET)})
    gw = FakeGateway(policy)
    gw.mount(SAMPLE_TARGET, sample_server(), run_id=RUN)
    return gw


type Opener = Callable[[PhaseSpec], AbstractAsyncContextManager[ToolSession]]


@pytest.fixture
def opener(gateway: FakeGateway) -> Opener:
    @asynccontextmanager
    async def open_session(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
        async with gateway.session(claims(spec.run_id)) as session:
            yield session

    return open_session


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def sink(bus: EventBus) -> EventSink:
    return EventSink.attached(bus)


type MakeRuntime = Callable[..., tuple[ReferenceRuntime, ScriptedModelClient]]


@pytest.fixture
def make_runtime(opener: Opener, bus: EventBus) -> MakeRuntime:
    def make(
        script: Iterable[ScriptStep], *, strict: bool = True
    ) -> tuple[ReferenceRuntime, ScriptedModelClient]:
        model = ScriptedModelClient(script, strict_tools=strict)
        return ReferenceRuntime(model, opener, bus), model

    return make


def _hooks(*extra: PhaseGate, stuck: str = "data_issue") -> PhaseHooks:
    return PhaseHooks((*generic_gates(stuck), *extra))


@pytest.fixture
def make_spec() -> Callable[..., PhaseSpec]:
    """Build the test visit's spec, with any fields replaced."""
    return _make_spec


@pytest.fixture
def make_hooks() -> Callable[..., PhaseHooks]:
    """The core's generic gates (stuck trigger ``data_issue``), then any extra gates."""
    return _hooks
