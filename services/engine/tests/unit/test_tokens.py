"""Phase tokens and their refresh, the engine token and the catalog token (plan 2.1).

The refresh rules run against the testkit's fakes, and then through the
engine's real refresh endpoint and JWKS with the ``identity-local`` issuer.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx2
import jwt
import pytest
from pydantic import SecretStr

from governor_core.budget import BudgetDimension
from governor_core.composition import Resolver
from governor_core.engine.tokens import (
    CATALOG_TOKEN_TTL,
    ENGINE_AUDIENCE,
    PHASE_AUDIENCE,
    RefreshRefusal,
    TokenRefreshError,
    TokenRefreshResponse,
    VisitTokens,
)
from governor_core.engine.workflow import resolve_domain
from governor_core.errors import ConfigurationError
from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import CATALOG_ROLE
from governor_core.policy.names import QualifiedTool
from governor_core.policy.pinned import PinnedCatalog, PinnedTarget, TargetSource, Trust
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus
from governor_core.ports.credentials import JWKS_MAX_AGE_SECONDS
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.ports.launcher import ImageRef
from governor_core.registry import Registry
from governor_core.types.tools import ToolSpec
from governor_engine.api import build_app
from governor_engine.runs import RunManager
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, wire
from governor_example.catalog import listing_server
from governor_identity_local import LocalCredentialIssuer, RotationPolicy
from governor_testkit.catalog import approve_kits, write_catalog
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.stores import FakeCallLog

T0 = datetime(2026, 12, 27, 12, tzinfo=UTC)
SUB = "run-1/phase-3"
RESAMPLE = QualifiedTool.parse("ds-tools/resample")

LIBRARY = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)
LIBRARY_CATALOG = approve_kits({"library": (listing_server(), LIBRARY)}).catalog
"""The example domain's catalog, approved from its server's offline listing."""


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


def call(
    sub: str = SUB, *, job_status: bool = False, status: CallStatus = CallStatus.OK
) -> CallRecord:
    return CallRecord(
        sub=sub,
        jti="j",
        kind=CallKind.TOOL,
        status=status,
        occurred_at=T0,
        tool=QualifiedTool.parse("ds-tools/get_stats"),
        job_status=job_status,
    )


class World:
    def __init__(
        self, *, budgets: Budgets | None = None, deadline: timedelta | None = None
    ) -> None:
        self.clock = Clock()
        self.issuer = FakeCredentialIssuer(clock=self.clock)
        self.log = FakeCallLog()
        self.tokens = VisitTokens(self.issuer, self.log, ttl=timedelta(minutes=5), clock=self.clock)
        self.budgets = budgets or Budgets()
        self.deadline = T0 + deadline if deadline is not None else None

    def open(self, sub: str = SUB) -> SecretStr:
        token = asyncio.run(
            self.tokens.open(
                run_id=sub.split("/")[0],
                sub=sub,
                role="ds.cleaning",
                deny=frozenset({RESAMPLE}),
                mem_scope="data-science:fp-1",
                deadline=self.deadline,
                budgets=self.budgets,
            )
        )
        return token.token

    def refresh(self, token: SecretStr) -> SecretStr:
        return asyncio.run(self.tokens.refresh(token)).token

    def refused(self, token: SecretStr) -> TokenRefreshError:
        with pytest.raises(TokenRefreshError) as caught:
            asyncio.run(self.tokens.refresh(token))
        return caught.value


def test_a_phase_token_has_the_visits_claims_and_lives_minutes() -> None:
    world = World(deadline=timedelta(minutes=30))
    claims = world.issuer.claims(world.open())
    assert claims is not None
    assert (claims.sub, claims.run_id, claims.role) == (SUB, "run-1", "ds.cleaning")
    assert claims.deny == frozenset({RESAMPLE})
    assert claims.mem_scope == "data-science:fp-1"
    assert claims.audience == PHASE_AUDIENCE
    assert claims.expires_at == T0 + timedelta(minutes=5)


def test_a_token_never_outlives_the_visits_deadline() -> None:
    world = World(deadline=timedelta(minutes=2))
    token = world.open()
    claims = world.issuer.claims(token)
    assert claims is not None and claims.expires_at == T0 + timedelta(minutes=2)
    world.clock.now += timedelta(minutes=1)
    renewed = world.issuer.claims(world.refresh(token))
    assert renewed is not None and renewed.expires_at == T0 + timedelta(minutes=2)


def test_refresh_renews_the_open_visits_token_with_the_same_claims() -> None:
    world = World(deadline=timedelta(minutes=30))
    first = world.open()
    world.clock.now += timedelta(minutes=3)
    second = world.refresh(first)
    old, new = world.issuer.claims(first), world.issuer.claims(second)
    assert old is not None and new is not None
    assert new.jti != old.jti
    assert new.model_dump(exclude={"jti", "expires_at"}) == old.model_dump(
        exclude={"jti", "expires_at"}
    )
    assert new.expires_at == world.clock.now + timedelta(minutes=5)
    # The renewed token renews in turn.
    world.clock.now += timedelta(minutes=3)
    world.refresh(second)


def test_refresh_stops_when_the_visit_closes() -> None:
    world = World()
    token = world.open()
    assert world.tokens.is_open(SUB)
    world.tokens.close(SUB)
    world.tokens.close(SUB)  # harmless twice
    assert not world.tokens.is_open(SUB)
    assert world.refused(token).reason is RefreshRefusal.VISIT_CLOSED


def test_refresh_stops_at_the_deadline() -> None:
    world = World(deadline=timedelta(minutes=10))
    token = world.open()
    world.clock.now = T0 + timedelta(minutes=4)
    token = world.refresh(token)
    world.clock.now = T0 + timedelta(minutes=8)
    token = world.refresh(token)
    claims = world.issuer.claims(token)
    assert claims is not None and claims.expires_at == world.deadline
    # Every token dies at the deadline at the latest, so none renews past it.
    world.clock.now = T0 + timedelta(minutes=10)
    assert world.refused(token).reason is RefreshRefusal.EXPIRED


def test_refresh_stops_once_the_gateway_recorded_the_tool_call_budget() -> None:
    world = World(budgets=Budgets(tool_calls=2))
    token = world.open()
    # Job-status polls, refused calls by another visit and other subjects do not count.
    world.log.append(call(job_status=True))
    world.log.append(call(sub="run-1/phase-2"))
    world.log.append(call())
    token = world.refresh(token)
    # A denied call counts: the gateway counted the attempt.
    world.log.append(call(status=CallStatus.DENIED))
    error = world.refused(token)
    assert error.reason is RefreshRefusal.BUDGET_SPENT
    assert error.dimension is BudgetDimension.TOOL_CALLS


def test_an_expired_or_unknown_token_is_not_renewed() -> None:
    world = World()
    token = world.open()
    world.clock.now += timedelta(minutes=5)
    assert world.refused(token).reason is RefreshRefusal.EXPIRED
    assert world.refused(SecretStr("fake.not-minted")).reason is RefreshRefusal.UNKNOWN_TOKEN


def test_the_engine_and_catalog_tokens_never_reach_a_refresh() -> None:
    world = World()
    engine = asyncio.run(
        world.tokens.engine_token(
            run_id="run-1", role="ds.engine", mem_scope="data-science:fp-1", ttl=timedelta(hours=1)
        )
    )
    catalog = asyncio.run(world.tokens.catalog_token(run_id="run-1"))
    engine_claims = world.issuer.claims(engine.token)
    catalog_claims = world.issuer.claims(catalog.token)
    assert engine_claims is not None and catalog_claims is not None
    assert (engine_claims.sub, engine_claims.role) == ("run-1/engine", "ds.engine")
    assert engine_claims.mem_scope == "data-science:fp-1"
    assert engine_claims.audience == ENGINE_AUDIENCE
    assert (catalog_claims.sub, catalog_claims.role) == ("run-1/catalog", CATALOG_ROLE)
    assert catalog_claims.expires_at == T0 + CATALOG_TOKEN_TTL
    for token in (engine.token, catalog.token):
        assert world.refused(token).reason is RefreshRefusal.UNKNOWN_TOKEN


def test_a_visit_opens_once() -> None:
    world = World()
    world.open()
    with pytest.raises(ValueError, match="already open"):
        world.open()


# ----- the engine's endpoints, with the local issuer ---------------------------------

POLICY = RotationPolicy(
    rotate_every=timedelta(days=7),
    publish_ahead=timedelta(minutes=10),
    max_token_ttl=timedelta(hours=13),
)
ISS = "https://engine.mrg.local"


def _client(tokens: VisitTokens, issuer: LocalCredentialIssuer) -> httpx2.AsyncClient:
    app = build_app(None, issuer=issuer, tokens=tokens)
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="https://engine.invalid"
    )


def test_the_refresh_endpoint_and_jwks_with_signed_tokens(tmp_path: Path) -> None:
    clock = Clock()
    issuer = LocalCredentialIssuer(tmp_path, issuer=ISS, policy=POLICY, clock=clock)
    log = FakeCallLog()
    tokens = VisitTokens(issuer, log, ttl=timedelta(minutes=5), clock=clock)

    async def scenario() -> None:
        first = await tokens.open(
            run_id="run-1",
            sub=SUB,
            role="ds.cleaning",
            deny=frozenset(),
            mem_scope=None,
            deadline=T0 + timedelta(minutes=30),
            budgets=Budgets(tool_calls=1),
        )
        async with _client(tokens, issuer) as client:
            keys = await client.get("/.well-known/jwks.json")
            assert keys.status_code == 200
            assert keys.headers["cache-control"] == f"public, max-age={JWKS_MAX_AGE_SECONDS}"
            jwk_set = jwt.PyJWKSet.from_dict(keys.json())

            bearer = {"Authorization": f"Bearer {first.token.get_secret_value()}"}
            clock.now += timedelta(minutes=2)
            renewed = await client.post("/tokens/refresh", headers=bearer)
            assert renewed.status_code == 200
            assert renewed.headers["cache-control"] == "no-store"
            reply = TokenRefreshResponse.model_validate_json(renewed.content)
            assert reply.expires_at == clock.now + timedelta(minutes=5)
            text = reply.token.get_secret_value()
            claims = jwt.decode(
                text,
                jwk_set[jwt.get_unverified_header(text)["kid"]].key,
                algorithms=["RS256"],
                audience="mcp-gateway",
                issuer=ISS,
                options={"verify_exp": False, "verify_iat": False, "verify_nbf": False},
            )
            assert (claims["sub"], claims["role"]) == (SUB, "ds.cleaning")

            log.append(call())
            spent = await client.post("/tokens/refresh", headers=bearer)
            assert spent.status_code == 403
            assert spent.json()["reason"] == "budget_spent"
            assert spent.json()["dimension"] == "tool_calls"
            assert text not in spent.text

            for headers in ({}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer x.y.z"}):
                refused = await client.post("/tokens/refresh", headers=headers)
                assert refused.status_code == 401
                assert refused.headers["www-authenticate"] == "Bearer"

            tokens.close(SUB)
            closed = await client.post("/tokens/refresh", headers=bearer)
            assert closed.status_code == 403 and closed.json()["reason"] == "visit_closed"

    asyncio.run(scenario())


def test_without_an_issuer_the_token_endpoints_answer_503() -> None:
    async def scenario() -> None:
        app = build_app(None)
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="https://engine.invalid"
        ) as client:
            assert (await client.get("/.well-known/jwks.json")).status_code == 503
            assert (await client.post("/tokens/refresh")).status_code == 503

    asyncio.run(scenario())


def test_the_engine_finds_the_local_issuer_and_serves_its_jwks(tmp_path: Path) -> None:
    """The compose stack selects ``local`` by name; the engine wires it into the run API."""
    registries = Registries()
    issuer = registries.credential_issuer.resolve(
        "local", {"key_dir": str(tmp_path), "issuer": ISS}
    )
    call_log = registries.call_log.resolve("memory", {})
    assert type(issuer.instance).__name__ == "LocalCredentialIssuer" and not issuer.degraded
    assert type(call_log.instance).__name__ == "InMemoryCallLog"

    operator_key = tmp_path / "operator" / "operator.key"
    operator_key.parent.mkdir()
    operator_key.write_text("operator-test-key\n")
    settings = EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "public_url": "https://engine.invalid:8443/",
            "tool_catalog": write_catalog(tmp_path / "catalog" / "catalog.json", LIBRARY_CATALOG),
            "operator_key_file": str(operator_key),
            "credential_issuer": {
                "adapter": "local",
                "options": {"key_dir": str(tmp_path), "issuer": ISS},
            },
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
        }
    )
    service = wire(settings, Resolver(), registries)

    async def scenario() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=service.app), base_url="https://engine.invalid"
        ) as client:
            keys = (await client.get("/.well-known/jwks.json")).json()["keys"]
            assert [k["kid"] for k in keys] == [next(tmp_path.glob("*.json")).stem]
            refused = await client.post("/tokens/refresh", headers={"Authorization": "Bearer x"})
            assert refused.status_code == 401

    asyncio.run(scenario())


def test_closing_a_run_closes_every_open_visit_of_that_run_only() -> None:
    world = World()
    mine = world.open("run-1/phase-0")
    world.open("run-1/phase-1")
    other = world.open("run-2/phase-0")
    world.tokens.close_run("run-1")
    assert not world.tokens.is_open("run-1/phase-0")
    assert not world.tokens.is_open("run-1/phase-1")
    assert world.refused(mine).reason is RefreshRefusal.VISIT_CLOSED
    assert world.tokens.is_open("run-2/phase-0")
    world.refresh(other)


def test_expired_tokens_are_forgotten_without_any_refresh() -> None:
    world = World()
    world.open("run-1/phase-0")
    world.tokens.close("run-1/phase-0")
    world.clock.now += timedelta(minutes=11)
    world.open("run-1/phase-1")
    assert len(world.tokens._minted) == 1  # the first visit's token is gone


def _example_settings(tmp_path: Path, **extra: object) -> EngineSettings:
    (tmp_path / "operator.key").write_text("operator-test-key\n")
    return EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "tool_catalog": write_catalog(tmp_path / "catalog.json", LIBRARY_CATALOG),
            "operator_key_file": str(tmp_path / "operator.key"),
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
            **extra,
        }
    )


def test_the_outbox_publisher_runs_for_the_apps_lifetime(tmp_path: Path) -> None:
    """Plan 4.3: with an outbox file the engine delivers in the background while it serves."""
    settings = _example_settings(
        tmp_path,
        outbox_path=str(tmp_path / "outbox.sqlite3"),
        gateway_mcp_url="https://gateway.invalid:3443/mcp",
    )
    service = wire(settings, Resolver(), Registries())

    async def scenario() -> list[str]:
        async with service.app.router.lifespan_context(service.app):
            await asyncio.sleep(0.05)
            return [t.get_name() for t in asyncio.all_tasks()]

    assert "memory-outbox" in asyncio.run(scenario())
    assert (tmp_path / "outbox.sqlite3").exists()


def test_an_outbox_without_the_gateways_shared_endpoint_is_refused(tmp_path: Path) -> None:
    settings = _example_settings(tmp_path, outbox_path=str(tmp_path / "outbox.sqlite3"))
    with pytest.raises(ConfigurationError, match="shared MCP endpoint"):
        wire(settings, Resolver(), Registries())


def test_an_outbox_that_cannot_be_opened_is_a_configuration_error(tmp_path: Path) -> None:
    settings = _example_settings(
        tmp_path,
        outbox_path=str(tmp_path / "missing" / "outbox.sqlite3"),
        gateway_mcp_url="https://gateway.invalid:3443/mcp",
    )
    with pytest.raises(ConfigurationError, match="memory outbox"):
        wire(settings, Resolver(), Registries())


def _names_only(domain: str) -> PinnedCatalog:
    """A catalog approving, by name only, every tool ``domain``'s roles name on its tool
    servers, and an image for each: enough for the engine to start, not to run."""
    pack = Registry(DOMAIN_PORT).create(domain)
    roles = resolve_domain(pack).policy.roles.values()
    launched = set(pack.engine_profile().tool_servers)
    by_target: dict[str, dict[str, ToolSpec]] = {target: {} for target in launched}
    for tool in {t for r in roles for t in r.tools if t.target in launched}:
        by_target[tool.target][tool.tool] = ToolSpec(name=tool.tool)
    image = ImageRef(repository=f"mr-governor/{domain}", digest="sha256:" + "0" * 64)
    return PinnedCatalog(
        targets={
            target: PinnedTarget.pin(
                tools,
                source=TargetSource.IMAGE,
                trust=Trust.FIRST_PARTY,
                approved_at=datetime(2026, 12, 28, tzinfo=UTC),
                image=image,
            )
            for target, tools in by_target.items()
        }
    )


def test_the_engine_imports_history_only_with_an_outbox_and_a_domain_that_reads_it(
    tmp_path: Path,
) -> None:
    """Plan 4.6, on the real wiring: the data-science pack reads GOVERNOR's runs; the
    example pack reads none; without an outbox nothing could be stored."""
    shared = {"gateway_mcp_url": "https://gateway.invalid:3443/mcp"}

    def manager(**extra: object) -> RunManager:
        service = wire(EngineSettings.model_validate(extra), Resolver(), Registries())
        assert service.manager is not None
        return service.manager

    base = _example_settings(tmp_path).model_dump(mode="json", exclude_unset=True)
    data_science = {
        **base,
        "domain": {"adapter": "data-science"},
        "tool_catalog": write_catalog(tmp_path / "ds.json", _names_only("data-science")),
    }
    assert manager(**data_science, outbox_path=str(tmp_path / "a.sqlite3"), **shared).imports
    assert not manager(**data_science).imports
    example = _example_settings(tmp_path, outbox_path=str(tmp_path / "b.sqlite3"), **shared)
    service = wire(example, Resolver(), Registries())
    assert service.manager is not None and not service.manager.imports


def test_with_a_domain_the_engine_refuses_to_start_without_an_output_guard() -> None:
    """G6 (plan 6.5): every domain declares an output guard; a guard port has no off mode."""
    settings = EngineSettings.model_validate(
        {"domain": {"adapter": "example"}, "worker_url": "https://worker.invalid"}
    )
    with pytest.raises(ConfigurationError, match="GOVERNOR_OUTPUT_GUARD"):
        wire(settings, Resolver(), Registries())
