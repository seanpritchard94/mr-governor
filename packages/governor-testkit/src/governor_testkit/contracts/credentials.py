"""The ``CredentialIssuer`` contract: tokens for the requested subject, unique
``jti``, the secret kept out of reprs, and a JWKS document."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from governor_core.ports.credentials import CredentialIssuer, IssuedToken, TokenRequest
from governor_testkit.contracts._support import run

__all__ = ["CredentialIssuerContract", "token_request"]


def token_request() -> TokenRequest:
    return TokenRequest(
        run_id="contract-run",
        sub="contract-run/phase-0",
        role="contract.agent",
        deny=frozenset(),
        audience=("mcp-gateway", "llm-gateway"),
        ttl=timedelta(minutes=5),
    )


class CredentialIssuerContract:
    @pytest.fixture
    def issuer(self) -> CredentialIssuer:
        """An issuer on the wall clock (the contract checks expiry against it)."""
        raise NotImplementedError("override issuer")

    def test_satisfies_the_protocol(self, issuer: CredentialIssuer) -> None:
        assert isinstance(issuer, CredentialIssuer)

    def test_mint_names_the_subject_and_expires_within_the_ttl(
        self, issuer: CredentialIssuer
    ) -> None:
        request = token_request()
        before = datetime.now(UTC)
        token = run(issuer.mint(request))
        after = datetime.now(UTC)
        assert isinstance(token, IssuedToken)
        assert token.sub == request.sub
        assert token.jti
        assert before < token.expires_at <= after + request.ttl

    def test_each_token_has_its_own_jti(self, issuer: CredentialIssuer) -> None:
        async def go() -> set[str]:
            tokens = [await issuer.mint(token_request()) for _ in range(3)]
            return {t.jti for t in tokens}

        assert len(run(go())) == 3

    def test_the_token_text_stays_out_of_reprs(self, issuer: CredentialIssuer) -> None:
        token = run(issuer.mint(token_request()))
        secret = token.token.get_secret_value()
        assert secret
        assert secret not in repr(token)
        assert secret not in str(token.model_dump())

    def test_jwks_is_a_key_set(self, issuer: CredentialIssuer) -> None:
        jwks = run(issuer.jwks())
        assert isinstance(jwks.get("keys"), list)
