"""A job tool's span records the job's final result, not its handle (review queue, 1.2 item 10).

The worker wraps each visit's session in ``Monitoring`` around ``call_tool``,
and the runtime's MCP session polls a job handle to its result inside
``call_tool``. So the span named after the submitting tool (``grid_search``)
gets the finished job's text, which the ``tuning-cv-holdout-gap`` judge
parses. This drives the worker's real wrapping over a real MCP-kit job tool,
behind the testkit's HTTP gateway; the compose layer shows the same for
ds-tools' own ``grid_search`` in Phoenix.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

from pydantic import HttpUrl, SecretStr

from governor_agent_worker.wiring import monitored_sessions
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.monitor import SpanKind
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolCall
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_mcp_kit.jobs import JobManager
from governor_mcp_kit.schemas import ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext
from governor_runtime.finish import finish_tool_spec
from governor_runtime.jobs import JobPolling
from governor_runtime.mcp_session import open_mcp_session
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.http import HttpGateway, serve_http_gateway
from governor_testkit.monitor import InMemoryMonitor

RUN = "run-j"
TARGET = "ds-tools"
GRID = QualifiedTool.parse(f"{TARGET}/grid_search")
STATUS = QualifiedTool.parse(f"{TARGET}/get_job_status")
OPEN_VISIT = QualifiedTool.parse(f"{TARGET}/open_visit")
FINAL = "GridSearchCV complete. Test balanced_accuracy: 0.8504 (CV mean: 0.8528)."


async def _no_wait(seconds: float) -> None:
    await asyncio.sleep(0.01)


class NoParams(ToolParams):
    pass


def _kit() -> KitServer:
    kit = KitServer(TARGET, jobs=JobManager(rss=None))

    @kit.job_tool(params=NoParams, description="A slow search, as ds-tools' grid_search.")
    async def grid_search(ctx: ToolContext, params: NoParams) -> ToolOutput:
        return ToolOutput(message=FINAL)

    return kit


def _token(issuer: FakeCredentialIssuer, role: str, sub: str) -> SecretStr:
    request = TokenRequest(
        sub=sub, run_id=RUN, role=role, audience=("mcp-gateway",), ttl=timedelta(hours=1)
    )
    return asyncio.run(issuer.mint(request)).token


def test_the_job_tools_span_records_the_polled_final_result() -> None:
    kit = _kit()
    issuer = FakeCredentialIssuer()
    agent = Role(name="ds.tuning", kind=RoleKind.AGENT, tools=frozenset({GRID, STATUS}))
    engine = Role(name="ds.engine", kind=RoleKind.ENGINE, tools=frozenset({OPEN_VISIT}))
    gateway = HttpGateway(
        PolicyModel(
            roles={r.name: r for r in (agent, engine)}, catalog=kit.catalog(TARGET).names()
        ),
        issuer,
    )
    gateway.mount(TARGET, kit.server, run_id=RUN)
    agent_token = _token(issuer, agent.name, f"{RUN}/phase-1")
    engine_token = _token(issuer, engine.name, f"{RUN}/engine")
    jobs = JobPolling(sleep=_no_wait)

    @asynccontextmanager
    async def open_session(spec: PhaseSpec) -> AsyncIterator[ToolSession]:
        async with open_mcp_session(
            str(spec.mcp_url), spec.token, denials=AGENTGATEWAY_DENIALS, jobs=jobs
        ) as session:
            yield session

    monitor = InMemoryMonitor()
    opened = monitored_sessions(open_session, monitor)

    async def go(base: str) -> str:
        url = f"{base}/runs/{RUN}/mcp"
        async with open_mcp_session(
            url, engine_token, denials=AGENTGATEWAY_DENIALS
        ) as engine_session:
            await engine_session.call_tool(
                ToolCall(
                    id="e1",
                    name=str(OPEN_VISIT),
                    arguments={"visit": 1, "sub": f"{RUN}/phase-1"},
                )
            )
        spec = PhaseSpec(
            run_id=RUN,
            phase="Tuning",
            visit=1,
            system=(Section(text="Tune.", source=Source.INSTRUCTION, key="frame"),),
            mcp_url=HttpUrl(url),
            token=agent_token,
            model_tier="standard",
            model="test-model",
            triggers=("success",),
            finish_tool=finish_tool_spec(("success",)),
        )
        async with opened(spec) as session:
            result = await session.call_tool(ToolCall(id="c1", name=str(GRID)))
        return result.text

    with serve_http_gateway(gateway) as base:
        text = asyncio.run(go(base))

    assert text == FINAL
    [span] = monitor.by_kind(SpanKind.TOOL)
    assert span.name == "grid_search"
    assert span.output == FINAL
    assert "job_id" not in str(span.output)
