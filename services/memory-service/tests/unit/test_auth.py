"""Verifying forwarded tokens against the engine's JWKS, as the gateway does."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import timedelta
from typing import TYPE_CHECKING

import httpx2
import pytest

from governor_core.budget import utc_now
from governor_memory_service.auth import JwksVerifier, MemoryClaims, TokenError, bearer_token

if TYPE_CHECKING:
    from tests.conftest import Tokens  # the fixture's type only

ISSUER = "https://engine:8443"
JWKS_URL = "https://engine:8443/.well-known/jwks.json"
SCOPE = "example:fp-1"


def verify(verifier: JwksVerifier, token: str) -> MemoryClaims:
    return asyncio.run(verifier.verify(token))


def test_an_engine_token_verifies_with_its_claims(tokens: Tokens) -> None:
    claims = verify(tokens.verifier(), tokens.mint())
    assert (claims.sub, claims.run_id, claims.role, claims.mem_scope) == (
        "run-1/engine",
        "run-1",
        "example.engine",
        SCOPE,
    )
    assert claims.jti


def test_a_phase_token_verifies_too(tokens: Tokens) -> None:
    assert verify(tokens.verifier(), tokens.phase()).sub == "run-1/phase-0"


def test_a_token_without_a_memory_scope_still_verifies(tokens: Tokens) -> None:
    # The tools refuse it; listing tools needs no scope.
    assert verify(tokens.verifier(), tokens.mint(mem_scope=None)).mem_scope is None


def test_the_wrong_audience_is_refused(tokens: Tokens) -> None:
    with pytest.raises(TokenError, match="(?i)audience"):
        verify(tokens.verifier(), tokens.mint(audience=("llm-gateway",)))


def test_another_issuer_is_refused(tokens: Tokens) -> None:
    # The engine's own keys, under another iss: the issuer check alone refuses it.
    forged = tokens.other("keys", issuer="https://someone-else").mint()
    with pytest.raises(TokenError, match="(?i)issuer"):
        verify(tokens.verifier(), forged)


def test_an_expired_token_is_refused(tokens: Tokens) -> None:
    past = utc_now() - timedelta(hours=1)
    old = tokens.other("past", clock=lambda: past)
    with pytest.raises(TokenError, match="expired"):
        verify(old.verifier(), old.mint(ttl=timedelta(minutes=5)))


def test_a_token_signed_by_an_unpublished_key_is_refused(tokens: Tokens) -> None:
    rogue = tokens.other("rogue").mint()
    with pytest.raises(TokenError, match="kid"):
        verify(tokens.verifier(), rogue)


def _unsigned(claims: dict[str, object]) -> str:
    def part(value: dict[str, object]) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'none', 'kid': 'k'})}.{part(claims)}."


def test_an_unsigned_token_is_refused(tokens: Tokens) -> None:
    token = _unsigned({"sub": "run-1/engine", "run_id": "run-1", "role": "x", "iss": ISSUER})
    with pytest.raises(TokenError, match="RS256"):
        verify(tokens.verifier(), token)


def test_garbage_is_refused(tokens: Tokens) -> None:
    with pytest.raises(TokenError, match="malformed"):
        verify(tokens.verifier(), "not-a-token")


def test_the_jwks_is_cached_and_an_unknown_kid_refetches_at_most_every_interval(
    tokens: Tokens,
) -> None:
    now = [0.0]
    verifier = tokens.verifier(clock=lambda: now[0])
    good = tokens.mint()
    rogue = tokens.other("rogue").mint()

    async def go() -> None:
        await verifier.verify(good)
        await verifier.verify(good)
        assert len(tokens.fetches) == 1
        now[0] = 5.0
        for _ in range(3):
            with pytest.raises(TokenError):
                await verifier.verify(rogue)
        assert len(tokens.fetches) == 1, "within the interval: no refetch"
        now[0] = 11.0
        with pytest.raises(TokenError):
            await verifier.verify(rogue)
        assert len(tokens.fetches) == 2, "one refetch after the interval"
        now[0] = 75.0  # past max-age: the next verify refetches
        await verifier.verify(good)
        assert len(tokens.fetches) == 3

    asyncio.run(go())
    assert tokens.fetches[0] == JWKS_URL


def test_a_jwks_that_cannot_be_read_refuses_every_token(tokens: Tokens) -> None:
    tokens.jwks_up = False
    with pytest.raises(TokenError, match="JWKS"):
        verify(tokens.verifier(), tokens.mint())


@pytest.mark.parametrize("body", ["[]", '"keys"', "<html>"])
def test_a_jwks_that_is_not_a_json_object_refuses_every_token(tokens: Tokens, body: str) -> None:
    verifier = JwksVerifier(
        jwks_url=JWKS_URL,
        issuer=ISSUER,
        audience="mcp-gateway",
        client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda r: httpx2.Response(200, text=body))
        ),
        clock=lambda: 0.0,
    )
    with pytest.raises(TokenError, match="JWKS"):
        verify(verifier, tokens.mint())


@pytest.mark.parametrize("header", [None, "", "Basic abc", "Bearer", "Bearer a b", "bearer x"])
def test_only_a_bearer_header_carries_a_token(header: str | None) -> None:
    with pytest.raises(TokenError):
        bearer_token(header)


def test_a_bearer_header_gives_its_token() -> None:
    assert bearer_token("Bearer abc.def.ghi") == "abc.def.ghi"
