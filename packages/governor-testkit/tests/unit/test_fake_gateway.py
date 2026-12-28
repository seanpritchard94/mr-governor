"""The fake gateway enforces the policy model with agentgateway's denial shapes."""

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer

from governor_core.engine_tools import DenialLedger, EngineTools, MissingGrantError, run_policy_hook
from governor_core.lifecycle import EngineGrants, parse_lifecycle, resolve_lifecycle
from governor_core.policy import (
    CATALOG_ROLE,
    PolicyModel,
    QualifiedTool,
    Role,
    RoleKind,
    ToolCatalog,
)
from governor_core.ports.call_log import CallStatus
from governor_core.ports.credentials import TokenRequest
from governor_core.ports.tools import ToolAuthorizationError, ToolSessionError
from governor_core.types.tools import ToolCall
from governor_testkit.credentials import FakeCredentialIssuer, TokenClaims
from governor_testkit.gateway import FakeGateway, JobProtocol, UnauthenticatedError
from governor_testkit.sample_server import sample_server

Q = QualifiedTool.parse
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
RUN = "run-1"


def run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coroutine)


def role(name: str, *tools: str, kind: RoleKind = RoleKind.AGENT) -> Role:
    return Role(name=name, kind=kind, tools=frozenset(Q(t) for t in tools))


def policy(*roles: Role) -> PolicyModel:
    catalog = frozenset(
        Q(f"contract/{t}") for t in ("echo", "fail", "secret", "slow", "get_job_status")
    )
    return PolicyModel(roles={r.name: r for r in roles}, catalog=catalog)


def claims(
    role_name: str,
    *,
    run_id: str = RUN,
    deny: frozenset[QualifiedTool] = frozenset(),
    expires: datetime | None = None,
) -> TokenClaims:
    return TokenClaims(
        sub=f"{run_id}/phase-0",
        jti="jti-1",
        run_id=run_id,
        role=role_name,
        deny=deny,
        expires_at=expires or NOW + timedelta(minutes=5),
    )


def call(name: str, **arguments: str) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=dict(arguments))


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


def gateway_for(*roles: Role, clock: Clock, run_id: str | None = RUN) -> FakeGateway:
    gateway = FakeGateway(policy(*roles), clock=clock)
    gateway.mount("contract", sample_server(), run_id=run_id)
    return gateway


def listed(
    gateway: FakeGateway, token: TokenClaims, *, endpoint: str | None = None, shared: bool = False
) -> list[str]:
    async def go() -> list[str]:
        async with gateway.session(token, endpoint=endpoint, shared=shared) as session:
            return sorted(spec.name for spec in await session.list_tools())

    return run(go())


def test_listing_shows_only_the_roles_tools(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo", "contract/fail"), clock=clock)
    assert listed(gateway, claims("r")) == ["contract/echo", "contract/fail"]


def test_the_deny_overlay_narrows_listing_and_calls(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo", "contract/fail"), clock=clock)
    token = claims("r", deny=frozenset({Q("contract/fail")}))
    assert listed(gateway, token) == ["contract/echo"]

    async def go() -> None:
        async with gateway.session(token) as session:
            await session.call_tool(call("contract/fail", reason="x"))

    with pytest.raises(ToolAuthorizationError, match="unknown resource"):
        run(go())


def test_the_catalog_role_lists_everything_and_calls_nothing(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)
    token = claims(CATALOG_ROLE)
    assert listed(gateway, token) == sorted(str(t) for t in gateway.policy.catalog)

    async def go() -> None:
        async with gateway.session(token) as session:
            await session.call_tool(call("contract/echo", text="x"))

    with pytest.raises(ToolAuthorizationError):
        run(go())


def test_the_catalog_role_lists_tools_outside_the_domain_catalog(clock: Clock) -> None:
    """As the compiled rule does (plan 6.6): an unapproved tool must show up in the listing."""
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)
    gateway.mount("rogue", sample_server())
    names = listed(gateway, claims(CATALOG_ROLE))
    assert "rogue/echo" in names
    assert "rogue/echo" not in listed(gateway, claims("r"))


def test_only_a_catalog_token_may_use_the_shared_endpoint(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)
    gateway.mount("shared", sample_server())
    names = listed(gateway, claims(CATALOG_ROLE), shared=True)
    # The shared targets only: no run's targets are reached there.
    assert names and all(n.startswith("shared/") for n in names)
    with pytest.raises(ToolSessionError, match="403"):
        listed(gateway, claims("r"), shared=True)


def test_an_unknown_role_holds_nothing(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)
    assert listed(gateway, claims("nobody")) == []


def test_a_tool_no_target_serves_is_refused_like_a_denial(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo", "other/echo"), clock=clock)

    async def go() -> None:
        async with gateway.session(claims("r")) as session:
            await session.call_tool(call("other/echo", text="x"))

    with pytest.raises(ToolAuthorizationError) as caught:
        run(go())
    assert caught.value.tool == Q("other/echo")


def test_a_token_for_another_run_gets_403(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)
    other = claims("r", run_id="run-2")

    async def call_on_run_1() -> None:
        async with gateway.session(other, endpoint=RUN) as session:
            await session.call_tool(call("contract/echo", text="x"))

    with pytest.raises(ToolAuthorizationError, match="authorization failed"):
        run(call_on_run_1())
    with pytest.raises(ToolSessionError, match="403"):
        listed(gateway, other, endpoint=RUN)
    # On its own run's endpoint the run's target does not exist.
    assert listed(gateway, other) == []


def test_a_shared_target_is_reachable_from_every_run(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock, run_id=None)
    assert listed(gateway, claims("r", run_id="run-7")) == ["contract/echo"]


def test_the_shared_endpoint_serves_shared_targets_to_engine_and_catalog_roles_only(
    clock: Clock,
) -> None:
    """``/mcp`` (plan 4.3): the outbox's engine token and the catalog token, and no agent role."""
    gateway = gateway_for(
        role("r", "contract/echo"),
        role("e", "contract/echo", kind=RoleKind.ENGINE),
        clock=clock,
        run_id=None,
    )
    gateway.mount("contract", sample_server(), run_id=RUN)

    async def shared(token: TokenClaims) -> list[str]:
        async with gateway.session(token, shared=True) as session:
            return sorted(spec.name for spec in await session.list_tools())

    assert run(shared(claims("e"))) == ["contract/echo"]
    assert "contract/echo" in run(shared(claims(CATALOG_ROLE)))
    with pytest.raises(ToolSessionError, match="403"):
        run(shared(claims("r")))


def test_an_expired_token_is_unauthenticated_not_denied(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/echo"), clock=clock)

    async def go() -> None:
        async with gateway.session(claims("r")) as session:
            await session.call_tool(call("contract/echo", text="x"))
            clock.now += timedelta(minutes=6)
            await session.call_tool(call("contract/echo", text="x"))

    with pytest.raises(UnauthenticatedError):
        run(go())


def test_an_unknown_token_is_unauthenticated(clock: Clock) -> None:
    gateway = FakeGateway(policy(), issuer=FakeCredentialIssuer(), clock=clock)

    async def go() -> None:
        async with gateway.session("not-a-token"):
            pass

    with pytest.raises(UnauthenticatedError):
        run(go())


def test_a_protocol_error_is_a_session_error_not_a_denial(clock: Clock) -> None:
    server = MCPServer("broken", log_level="WARNING")

    @server.tool()
    def boom() -> str:
        from mcp.shared.exceptions import MCPError

        raise MCPError(-32602, "invalid params")

    gateway = FakeGateway(policy(role("r", "broken/boom")), clock=clock)
    gateway.mount("broken", server, run_id=RUN)

    async def go() -> None:
        async with gateway.session(claims("r")) as session:
            await session.call_tool(call("broken/boom"))

    with pytest.raises(ToolSessionError) as caught:
        run(go())
    assert not isinstance(caught.value, ToolAuthorizationError)


def test_the_call_log_records_every_call_with_its_outcome(clock: Clock) -> None:
    gateway = gateway_for(
        role("r", "contract/echo", "contract/slow", "contract/get_job_status"), clock=clock
    )
    token = claims("r")

    async def go() -> None:
        async with gateway.session(token) as session:
            await session.call_tool(call("contract/echo", text="x"))
            await session.call_tool(call("contract/slow", text="later"))
            with pytest.raises(ToolAuthorizationError):
                await session.call_tool(call("contract/secret"))

    run(go())
    records = gateway.call_log.all
    assert [(str(r.tool), r.status, r.job_status) for r in records] == [
        ("contract/echo", CallStatus.OK, False),
        ("contract/slow", CallStatus.OK, False),
        ("contract/get_job_status", CallStatus.OK, True),
        ("contract/get_job_status", CallStatus.OK, True),
        ("contract/get_job_status", CallStatus.OK, True),
        ("contract/secret", CallStatus.DENIED, False),
    ]
    assert {(r.sub, r.jti) for r in records} == {(token.sub, token.jti)}
    # Job polls do not count against the budget; the denied attempt does.
    assert run(gateway.call_log.spend(token.sub)).tool_calls == 3


def test_polling_needs_the_job_status_grant(clock: Clock) -> None:
    gateway = gateway_for(role("r", "contract/slow"), clock=clock)

    async def go() -> None:
        async with gateway.session(claims("r")) as session:
            await session.call_tool(call("contract/slow", text="later"))

    with pytest.raises(ToolAuthorizationError) as caught:
        run(go())
    assert caught.value.tool == Q("contract/get_job_status")


def test_a_job_that_never_finishes_is_an_error_result(clock: Clock) -> None:
    gateway = FakeGateway(
        policy(role("r", "contract/slow", "contract/get_job_status")),
        clock=clock,
        jobs=JobProtocol(max_polls=2),
    )
    gateway.mount("contract", sample_server(), run_id=RUN)

    async def go() -> bool:
        async with gateway.session(claims("r")) as session:
            result = await session.call_tool(
                ToolCall(id="c", name="contract/slow", arguments={"text": "x", "polls": 5})
            )
            return result.is_error

    assert run(go())


def test_mounting_twice_or_a_bad_target_is_refused(clock: Clock) -> None:
    gateway = gateway_for(role("r"), clock=clock)
    with pytest.raises(ValueError, match="already mounted"):
        gateway.mount("contract", sample_server(), run_id=RUN)
    with pytest.raises(ValueError, match="lowercase"):
        gateway.mount("Bad_Target", sample_server())


# ----- the real path: lifecycle, policy, issuer, gateway, facade ------------------

LIFECYCLE = """
domain: contract_v1
initial_phase: Work
model_tiers: [standard]
default_model_tier: standard
roles:
  contract.work: { tools: [contract/echo, contract/slow, contract/get_job_status] }
  contract.engine: { kind: engine, tools: [] }
phases:
  - id: Work
    role: contract.work
    prompt: prompts/work.txt
    transitions:
      - { "on": success, target: null }
"""


def test_a_phase_token_sees_the_phases_tools_through_the_real_path() -> None:
    catalog = ToolCatalog.of(
        ["contract/echo", "contract/fail", "contract/slow", "contract/get_job_status"],
        engine_only=["contract/secret"],
    )
    resolved = resolve_lifecycle(
        parse_lifecycle(LIFECYCLE),
        catalog=catalog,
        engine=EngineGrants(declared=frozenset({Q("contract/secret")})),
    )
    issuer = FakeCredentialIssuer()
    gateway = FakeGateway(resolved.policy, issuer=issuer)
    gateway.mount("contract", sample_server(), run_id=RUN)

    async def go() -> tuple[list[str], list[str]]:
        phase = await issuer.mint(
            TokenRequest(
                run_id=RUN,
                sub=f"{RUN}/phase-0",
                role=resolved.phase_role("Work"),
                audience=("mcp-gateway",),
                ttl=timedelta(minutes=5),
            )
        )
        engine = await issuer.mint(
            TokenRequest(
                run_id=RUN,
                sub=RUN,
                role="contract.engine",
                audience=("mcp-gateway",),
                ttl=timedelta(minutes=5),
            )
        )
        async with gateway.session(phase.token) as agent, gateway.session(engine.token) as eng:
            return (
                sorted(s.name for s in await agent.list_tools()),
                sorted(s.name for s in await eng.list_tools()),
            )

    agent_tools, engine_tools = run(go())
    assert agent_tools == ["contract/echo", "contract/get_job_status", "contract/slow"]
    assert engine_tools == ["contract/secret"]


def test_the_engine_facade_fails_the_run_on_a_gateway_denial(clock: Clock) -> None:
    gateway = gateway_for(role("ds.engine", "contract/echo", kind=RoleKind.ENGINE), clock=clock)
    ledger = DenialLedger()

    async def hook() -> str:
        async with gateway.session(claims("ds.engine")) as session:
            tools = EngineTools(session, ledger, clock=clock)
            await tools.call("contract/echo", {"text": "fine"})
            try:
                await tools.call("contract/secret")
            except ToolAuthorizationError:
                return "the hook swallowed the denial"
        return "unreachable"

    with pytest.raises(MissingGrantError) as caught:
        run(run_policy_hook(ledger, "preflight", hook))
    (denial,) = caught.value.denials
    assert denial.tool == Q("contract/secret")
    assert denial.hook == "preflight"
    assert denial.detail == "unknown resource"


def test_the_gateway_judges_expiry_on_the_issuers_clock(clock: Clock) -> None:
    issuer = FakeCredentialIssuer(clock=clock)  # NOW, in the past of the wall clock or not
    gateway = FakeGateway(policy(role("r", "contract/echo")), issuer=issuer)
    gateway.mount("contract", sample_server(), run_id=RUN)

    async def go() -> list[str]:
        token = await issuer.mint(
            TokenRequest(
                run_id=RUN,
                sub=f"{RUN}/phase-0",
                role="r",
                audience=("mcp-gateway",),
                ttl=timedelta(minutes=5),
            )
        )
        async with gateway.session(token.token) as session:
            names = [s.name for s in await session.list_tools()]
            clock.now += timedelta(minutes=6)
            with pytest.raises(UnauthenticatedError):
                await session.list_tools()
            return names

    assert run(go()) == ["contract/echo"]
