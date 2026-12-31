"""The decision caller's token file (plan 6.4): minted by the engine, replaced on rotation."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

import httpx2
import jwt
import pytest
import yaml
from pydantic import ValidationError

from governor_core.composition import Resolver
from governor_core.engine.tokens import DECISION_AUDIENCE
from governor_core.ports.launcher import ImageRef
from governor_engine.decision_tokens import (
    DECISION_CALLER_ROLE,
    DecisionTokenSettings,
    DecisionTokenWriter,
)
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, wire
from governor_example.catalog import listing_server
from governor_testkit.catalog import approve_kits, write_catalog
from governor_testkit.credentials import FakeCredentialIssuer

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)


def settings(path: Path, **extra: object) -> DecisionTokenSettings:
    return DecisionTokenSettings.model_validate(
        {"path": str(path), "models": ["jev-1.16.0"], **extra}
    )


def test_the_file_holds_a_token_for_the_llm_listener_naming_only_its_models(
    tmp_path: Path,
) -> None:
    issuer = FakeCredentialIssuer()
    path = tmp_path / "token"
    asyncio.run(DecisionTokenWriter(issuer, settings(path)).write_once())
    claims = issuer.claims(path.read_text())
    assert claims is not None
    assert claims.sub == "guard-service/decisions"
    assert claims.role == DECISION_CALLER_ROLE
    assert claims.audience == DECISION_AUDIENCE  # not the MCP listener's
    assert claims.models == {"jev-1.16.0"}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["token"]  # no staged file left


def test_each_rotation_replaces_the_token(tmp_path: Path) -> None:
    """A new jti every rotation: the gateway keys a decision caller's call bucket by it."""
    issuer = FakeCredentialIssuer()
    path = tmp_path / "token"
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    writer = DecisionTokenWriter(
        issuer, settings(path, rotate_seconds=7, ttl_seconds=60), sleep=sleep
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(writer.run())
    assert sleeps == [7, 7, 7]
    assert len({c.jti for c in issuer.issued}) == 3
    claims = issuer.claims(path.read_text())
    assert claims is not None and claims.jti == issuer.issued[-1].jti


def test_a_failed_write_is_retried_at_the_next_rotation(tmp_path: Path) -> None:
    issuer = FakeCredentialIssuer()
    path = tmp_path / "missing-dir" / "token"
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 1:
            path.parent.mkdir()
        else:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(DecisionTokenWriter(issuer, settings(path), sleep=sleep).run())
    assert path.is_file() and len(issuer.issued) == 2


def test_rotation_must_leave_a_read_token_time_to_be_used(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="half of ttl_seconds"):
        settings(tmp_path / "t", rotate_seconds=61, ttl_seconds=120)
    with pytest.raises(ValidationError):
        settings(tmp_path / "t", models=[])


@pytest.mark.parametrize("many", [False, True], ids=["one-object", "two-callers"])
def test_the_engine_writes_each_callers_token_at_start(tmp_path: Path, many: bool) -> None:
    """The real path: ``GOVERNOR_DECISION_TOKENS`` through the composition root, the
    local issuer's signature, written at start-up and stopped at shutdown. A single
    object is one caller (guard-service's); a list gives each caller its own file."""
    iss = "https://engine.mrg.local"
    guard = tmp_path / "guard-token" / "token"
    memory = tmp_path / "memory-token" / "token"
    guard.parent.mkdir()
    memory.parent.mkdir()
    (tmp_path / "keys").mkdir(mode=0o700)
    (tmp_path / "operator.key").write_text("operator-test-key\n")
    guard_caller = {"path": str(guard), "models": ["jev-1.16.0"]}
    memory_caller = {"path": str(memory), "caller": "memory-service", "models": ["jev-1.16.0"]}
    settings = EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "tool_catalog": write_catalog(
                tmp_path / "catalog.json",
                approve_kits({"library": (listing_server(), NOTES)}).catalog,
            ),
            "credential_issuer": {
                "adapter": "local",
                "options": {"key_dir": str(tmp_path / "keys"), "issuer": iss},
            },
            "decision_tokens": [guard_caller, memory_caller] if many else guard_caller,
            "operator_key_file": str(tmp_path / "operator.key"),
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
        }
    )
    paths = [guard, memory] if many else [guard]
    service = wire(settings, Resolver(), Registries())

    async def scenario() -> list[dict[str, object]]:
        async with service.app.router.lifespan_context(service.app):
            for _ in range(100):
                if all(path.is_file() for path in paths):
                    break
                await asyncio.sleep(0.01)
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=service.app), base_url="https://engine.invalid"
            ) as client:
                keys = (await client.get("/.well-known/jwks.json")).json()
        key = jwt.PyJWKSet.from_dict(keys).keys[0]
        return [
            jwt.decode(
                path.read_text(),
                key=key,
                algorithms=["EdDSA", "ES256", "RS256"],
                audience="llm-gateway",
                issuer=iss,
            )
            for path in paths
        ]

    claims = asyncio.run(scenario())
    assert [c["sub"] for c in claims] == (
        ["guard-service/decisions", "memory-service/decisions"]
        if many
        else ["guard-service/decisions"]
    )
    assert all(c["models"] == ["jev-1.16.0"] for c in claims)
    if not many:
        assert not memory.exists()


@pytest.mark.parametrize(
    ("second", "what"),
    [
        ({"path": "/t/b", "models": ["jev-1.16.0"]}, "caller"),
        ({"path": "/t/a", "caller": "memory-service", "models": ["jev-1.16.0"]}, "path"),
        ({"path": "/t/x/../a", "caller": "memory-service", "models": ["jev-1.16.0"]}, "path"),
    ],
)
def test_each_decision_caller_and_path_appears_once(second: dict[str, object], what: str) -> None:
    """Two writers on one file would overwrite each other; one caller twice holds two buckets."""
    first = {"path": "/t/a", "models": ["jev-1.16.0"]}
    with pytest.raises(ValidationError, match=f"each decision token {what} may appear once"):
        EngineSettings.model_validate({"decision_tokens": [first, second]})


LIVE_OVERRIDE = Path(__file__).parents[4] / "infra" / "compose" / "live.override.yaml"


def test_the_live_stacks_callers_parse_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``GOVERNOR_DECISION_TOKENS`` as the live stack sets it (record 0048): one caller
    for guard-service and one for memory-service, each with its own file; and a single
    object or ``null`` as the variable's other forms."""
    override = yaml.safe_load(LIVE_OVERRIDE.read_text("utf-8"))
    value = override["services"]["engine"]["environment"]["GOVERNOR_DECISION_TOKENS"]
    monkeypatch.setenv("GOVERNOR_DECISION_TOKENS", value)
    callers = EngineSettings().decision_tokens
    assert [(c.caller, c.path) for c in callers] == [
        ("guard-service", "/decision-token/token"),
        ("memory-service", "/memory-decision-token/token"),
    ]
    monkeypatch.setenv("GOVERNOR_DECISION_TOKENS", '{"path": "/t/a", "models": ["jev-1.16.0"]}')
    assert [c.caller for c in EngineSettings().decision_tokens] == ["guard-service"]
    monkeypatch.setenv("GOVERNOR_DECISION_TOKENS", "null")
    assert EngineSettings().decision_tokens == ()
