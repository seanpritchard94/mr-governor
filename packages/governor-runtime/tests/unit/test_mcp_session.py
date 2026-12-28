"""``McpToolSession`` details beyond the contract: names, run binding, tokens, and
structured content through a job (review queue, open finding 12)."""

import asyncio
import itertools
import json
from collections.abc import Callable, Iterator
from datetime import timedelta

import httpx2
import pytest
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, HttpUrl, SecretStr

from governor_core.events import EventBus, ToolCalled
from governor_core.gates import generic_gates
from governor_core.hooks import PhaseHooks
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.runtime import PhaseSpec
from governor_core.ports.tools import ToolAuthorizationError, ToolLimitError, ToolSessionError
from governor_core.types.messages import Section, Source
from governor_core.types.tools import ToolCall, ToolResult
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_runtime.finish import finish_tool_spec
from governor_runtime.jobs import JobPolling
from governor_runtime.mcp_session import from_wire_name, open_mcp_session, to_wire_name
from governor_runtime.runtime import ReferenceRuntime
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.events import EventSink
from governor_testkit.gateway.http import HttpGateway, serve_http_gateway
from governor_testkit.gateway.jobs import JobHandle, JobResult, JobState, JobStatus
from governor_testkit.scripted_llm import ScriptedModelClient, call, finish

RUN, OTHER = "run-a", "run-b"
ROLE = "ds.modeling"
STACK = QualifiedTool.parse("ds-tools/stack_models")
STATUS = QualifiedTool.parse("ds-tools/get_job_status")


class Refused(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refusal_code: str
    message: str


def _ds_server() -> MCPServer:
    """A slow tool whose job ends in a refusal, as ``stack_models`` refuses a resampled split."""
    server: MCPServer = MCPServer("ds-tools", log_level="WARNING")
    ids = itertools.count(1)
    polls: dict[str, int] = {}

    @server.tool()
    def stack_models() -> JobHandle:
        job_id = f"job-{next(ids)}"
        polls[job_id] = 1
        return JobHandle(job_id=job_id)

    @server.tool()
    def get_job_status(job_id: str) -> JobStatus:
        if polls[job_id] > 0:
            polls[job_id] -= 1
            return JobStatus(status=JobState.RUNNING)
        refused = Refused(refusal_code="resampled_split", message="refused: resampled split")
        return JobStatus(
            status=JobState.COMPLETE,
            result=JobResult(text=refused.message, structured_content=refused.model_dump()),
        )

    return server


async def _no_wait(seconds: float) -> None:
    return None


NO_WAIT = JobPolling(sleep=_no_wait)


@pytest.fixture(scope="module")
def served() -> Iterator[tuple[str, FakeCredentialIssuer]]:
    issuer = FakeCredentialIssuer()
    role = Role(name=ROLE, kind=RoleKind.AGENT, tools=frozenset({STACK, STATUS}))
    gateway = HttpGateway(
        PolicyModel(roles={ROLE: role}, catalog=frozenset({STACK, STATUS})), issuer
    )
    gateway.mount("ds-tools", _ds_server(), run_id=RUN)
    with serve_http_gateway(gateway) as base:
        yield base, issuer


def _token(issuer: FakeCredentialIssuer, run_id: str = RUN, ttl: float = 3600) -> SecretStr:
    request = TokenRequest(
        sub=f"{run_id}-visit",
        run_id=run_id,
        role=ROLE,
        audience=("mcp-gateway",),
        ttl=timedelta(seconds=ttl),
    )
    return asyncio.run(issuer.mint(request)).token


def test_wire_names_round_trip() -> None:
    assert to_wire_name(STACK) == "ds-tools_stack_models"
    assert from_wire_name("ds-tools_stack_models") == STACK
    assert from_wire_name("memory_recall_memory") == QualifiedTool.parse("memory/recall_memory")
    assert from_wire_name("nounderscore") is None
    assert from_wire_name("Bad.Target_x") is None


def test_a_job_result_keeps_its_structured_content(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    base, issuer = served
    token = _token(issuer)

    async def go() -> object:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp", token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
        ) as session:
            return await session.call_tool(ToolCall(id="c1", name=str(STACK)))

    result = asyncio.run(go())
    assert isinstance(result, ToolResult)
    assert result.refusal_code == "resampled_split"
    assert result.text == "refused: resampled split"


def test_the_runtime_publishes_a_job_refusal_code(served: tuple[str, FakeCredentialIssuer]) -> None:
    """The resample rule's input end to end: a slow tool's refusal reaches the event (finding 12)."""
    base, issuer = served
    token = _token(issuer)
    triggers = ("success", "below_threshold")
    spec = PhaseSpec(
        run_id=RUN,
        phase="Modeling",
        visit=3,
        system=(Section(text="Model.", source=Source.INSTRUCTION),),
        mcp_url=HttpUrl(f"{base}/runs/{RUN}/mcp"),
        token=token,
        model_tier="standard",
        model="m",
        triggers=triggers,
        finish_tool=finish_tool_spec(triggers),
    )
    bus = EventBus()
    sink = EventSink.attached(bus)
    model = ScriptedModelClient([call(str(STACK)), finish("below_threshold")])
    runtime = ReferenceRuntime(
        model,
        lambda s: open_mcp_session(
            str(s.mcp_url), s.token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
        ),
        bus,
    )
    outcome = asyncio.run(runtime.run_phase(spec, PhaseHooks(generic_gates("below_threshold"))))
    assert outcome.trigger == "below_threshold"
    [event] = sink.of_type(ToolCalled)
    assert event.tool == str(STACK)
    assert event.refusal_code == "resampled_split"
    assert event.visit == 3


def test_a_token_for_another_run_is_refused(served: tuple[str, FakeCredentialIssuer]) -> None:
    base, issuer = served
    token = _token(issuer, OTHER)

    async def go() -> None:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp", token, denials=AGENTGATEWAY_DENIALS
        ) as session:
            await session.list_tools()

    with pytest.raises(ToolSessionError, match="403"):
        asyncio.run(go())


def test_an_unknown_token_is_refused(served: tuple[str, FakeCredentialIssuer]) -> None:
    base, _ = served

    async def go() -> None:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp", SecretStr("nope"), denials=AGENTGATEWAY_DENIALS
        ) as session:
            await session.list_tools()

    with pytest.raises(ToolSessionError):
        asyncio.run(go())


def test_an_unreachable_gateway_is_a_session_error() -> None:
    async def go() -> None:
        async with open_mcp_session(
            "http://127.0.0.1:9/runs/x/mcp", SecretStr("t"), denials=AGENTGATEWAY_DENIALS
        ) as session:
            await session.list_tools()

    with pytest.raises(ToolSessionError):
        asyncio.run(go())


def test_errors_the_caller_raises_inside_the_session_pass_through(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    base, issuer = served
    token = _token(issuer)

    async def go() -> None:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp", token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
        ):
            raise TimeoutError("the caller's own timeout")

    with pytest.raises(TimeoutError, match="the caller's own timeout"):
        asyncio.run(go())


def test_a_dropped_connection_during_a_call_is_a_session_error(
    served: tuple[str, FakeCredentialIssuer], monkeypatch: pytest.MonkeyPatch
) -> None:
    base, issuer = served
    token = _token(issuer)

    async def go() -> None:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp", token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
        ) as session:
            client = session._client  # the SDK client under the session

            async def dropped(*args: object, **kwargs: object) -> object:
                raise httpx2.ReadError("connection dropped")

            monkeypatch.setattr(client, "call_tool", dropped)
            await session.call_tool(ToolCall(id="c1", name=str(STACK)))

    with pytest.raises(ToolSessionError, match="connection failed"):
        asyncio.run(go())


def test_a_kit_job_refusal_and_the_visit_fence_reach_the_session_over_http() -> None:
    """The MCP kit's real job convention (1.1) through the runtime's HTTP session."""
    from governor_mcp_kit.jobs import JobManager
    from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
    from governor_mcp_kit.server import KitServer, ToolContext

    class NoParams(ToolParams):
        pass

    kit = KitServer("ds-tools", jobs=JobManager(rss=None))

    @kit.job_tool(params=NoParams, description="Refuse, as stack_models does.")
    async def stack_models(ctx: ToolContext, params: NoParams) -> ToolOutput:
        raise ToolFailure("refused: resampled split", code="resampled_split")

    issuer = FakeCredentialIssuer()
    open_visit = QualifiedTool.parse("ds-tools/open_visit")
    role = Role(name=ROLE, kind=RoleKind.AGENT, tools=frozenset({STACK, STATUS}))
    engine = Role(name="ds.engine", kind=RoleKind.ENGINE, tools=frozenset({open_visit}))
    gateway = HttpGateway(
        PolicyModel(
            roles={ROLE: role, engine.name: engine}, catalog=kit.catalog("ds-tools").names()
        ),
        issuer,
    )
    gateway.mount("ds-tools", kit.server, run_id=RUN)
    engine_token = asyncio.run(
        issuer.mint(
            TokenRequest(
                sub=f"{RUN}/engine",
                run_id=RUN,
                role="ds.engine",
                audience=("mcp-gateway",),
                ttl=timedelta(hours=1),
            )
        )
    ).token

    agent_token = _token(issuer)

    async def go(base: str) -> tuple[ToolResult, ToolResult]:
        url = f"{base}/runs/{RUN}/mcp"
        async with open_mcp_session(
            url, agent_token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
        ) as session:
            fenced = await session.call_tool(ToolCall(id="c0", name=str(STACK)))
            async with open_mcp_session(
                url, engine_token, denials=AGENTGATEWAY_DENIALS, jobs=NO_WAIT
            ) as engine_session:
                await engine_session.call_tool(
                    ToolCall(
                        id="e1",
                        name=str(open_visit),
                        arguments={"visit": 1, "sub": f"{RUN}/phase-1"},
                    )
                )
            refused = await session.call_tool(ToolCall(id="c1", name=str(STACK)))
        return fenced, refused

    with serve_http_gateway(gateway) as base:
        fenced, refused = asyncio.run(go(base))
    assert fenced.is_error and fenced.refusal_code == "visit_closed"
    assert refused.is_error
    assert refused.refusal_code == "resampled_split"
    assert refused.text == "refused: resampled split"


# ----- the gateway's tool-call limit refusal (plan 2.4) -----------------------------

OVER_LIMIT = "rate limit exceeded (retry after 31535999s; limit 3, remaining 0)"


class _OverLimit(httpx2.AsyncBaseTransport):
    """agentgateway's answer to a call over the token's limit, as spike S1 measured it:
    HTTP 200, an ``isError`` result, and ``x-ratelimit-remaining: 0``. ``header`` and
    ``text`` vary it, to show both marks are needed."""

    def __init__(self, *, header: str | None = "0", text: str = OVER_LIMIT) -> None:
        self._inner = httpx2.AsyncHTTPTransport()
        self._header = header
        self._text = text

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            body = json.loads(request.content or b"{}")
            if isinstance(body, dict) and body.get("method") == "tools/call":
                headers = {"content-type": "application/json"}
                if self._header is not None:
                    headers |= {"x-ratelimit-limit": "3", "x-ratelimit-remaining": self._header}
                result = {"content": [{"type": "text", "text": self._text}], "isError": True}
                reply = {"jsonrpc": "2.0", "id": body["id"], "result": result}
                return httpx2.Response(200, headers=headers, json=reply, request=request)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _call_over(
    served: tuple[str, FakeCredentialIssuer], transport: httpx2.AsyncBaseTransport
) -> ToolResult:
    base, issuer = served
    token = _token(issuer)

    async def go() -> ToolResult:
        async with open_mcp_session(
            f"{base}/runs/{RUN}/mcp",
            token,
            denials=AGENTGATEWAY_DENIALS,
            jobs=NO_WAIT,
            transport=transport,
        ) as session:
            return await session.call_tool(ToolCall(id="c1", name=str(STACK)))

    return asyncio.run(go())


def test_a_call_over_the_tool_call_limit_is_a_limit_denial(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    with pytest.raises(ToolLimitError) as raised:
        _call_over(served, _OverLimit())
    assert isinstance(raised.value, ToolAuthorizationError)  # a denial like any other
    assert raised.value.tool == STACK


@pytest.mark.parametrize(
    "transport",
    [
        pytest.param(lambda: _OverLimit(header=None), id="no-limit-header"),
        pytest.param(lambda: _OverLimit(header="2"), id="limit-not-spent"),
        pytest.param(lambda: _OverLimit(text="the tool failed"), id="other-error-text"),
    ],
)
def test_a_tool_error_without_both_marks_stays_a_tool_error(
    served: tuple[str, FakeCredentialIssuer],
    transport: Callable[[], httpx2.AsyncBaseTransport],
) -> None:
    result = _call_over(served, transport())
    assert result.is_error


def test_the_runtime_tells_the_model_the_budget_is_spent(
    served: tuple[str, FakeCredentialIssuer],
) -> None:
    base, issuer = served
    spec = PhaseSpec(
        run_id=RUN,
        phase="Modeling",
        visit=0,
        system=(Section(text="Model.", source=Source.INSTRUCTION),),
        mcp_url=HttpUrl(f"{base}/runs/{RUN}/mcp"),
        token=_token(issuer),
        model_tier="standard",
        model="m",
        triggers=("success",),
        finish_tool=finish_tool_spec(("success",)),
    )
    bus = EventBus()
    sink = EventSink.attached(bus)
    model = ScriptedModelClient([call(str(STACK)), finish("success")])
    runtime = ReferenceRuntime(
        model,
        lambda s: open_mcp_session(
            str(s.mcp_url),
            s.token,
            denials=AGENTGATEWAY_DENIALS,
            jobs=NO_WAIT,
            transport=_OverLimit(),
        ),
        bus,
    )
    asyncio.run(runtime.run_phase(spec, PhaseHooks(generic_gates("success"))))
    [event] = sink.of_type(ToolCalled)
    assert event.is_error and event.reached_gateway
    assert "tool-call budget is spent" in event.result_preview
