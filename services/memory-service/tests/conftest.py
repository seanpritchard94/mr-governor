"""Tokens signed as the engine signs them, and a JWKS served to the verifier in process.

``Tokens`` wraps identity-local (the engine's issuer) on a temporary key
directory; ``jwks_transport`` serves its key set over an ``httpx2`` mock
transport, counting fetches, so the verifier's real HTTP and JWT code runs
with no network.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import httpx2
import pytest

from governor_core.budget import utc_now
from governor_core.engine.tokens import ENGINE_AUDIENCE, PHASE_AUDIENCE, engine_subject
from governor_core.ports.credentials import TokenRequest
from governor_identity_local import LocalCredentialIssuer, RotationPolicy
from governor_memory_service.auth import JwksVerifier

ISSUER = "https://engine:8443"
JWKS_URL = "https://engine:8443/.well-known/jwks.json"
SCOPE = "example:fp-1"


@dataclass
class Tokens:
    issuer: LocalCredentialIssuer
    root: Path
    fetches: list[str] = field(default_factory=list)
    jwks_up: bool = True
    ISSUER = ISSUER
    JWKS_URL = JWKS_URL
    SCOPE = SCOPE

    def other(
        self, name: str, *, clock: Callable[[], datetime] = utc_now, issuer: str = ISSUER
    ) -> Tokens:
        """An issuer with its own keys (``name`` reuses a directory, and so its keys)."""
        key_dir = self.root / name
        key_dir.mkdir(mode=0o700, exist_ok=True)
        return Tokens(make_issuer(key_dir, clock, issuer=issuer), self.root)

    def mint(
        self,
        *,
        run_id: str = "run-1",
        sub: str | None = None,
        role: str = "example.engine",
        mem_scope: str | None = SCOPE,
        audience: tuple[str, ...] = ENGINE_AUDIENCE,
        ttl: timedelta = timedelta(minutes=5),
    ) -> str:
        request = TokenRequest(
            run_id=run_id,
            sub=sub if sub is not None else engine_subject(run_id),
            role=role,
            mem_scope=mem_scope,
            audience=audience,
            ttl=ttl,
        )
        return asyncio.run(self.issuer.mint(request)).token.get_secret_value()

    def phase(self, *, run_id: str = "run-1", mem_scope: str | None = SCOPE) -> str:
        return self.mint(
            run_id=run_id,
            sub=f"{run_id}/phase-0",
            role="example.collect",
            mem_scope=mem_scope,
            audience=PHASE_AUDIENCE,
        )

    def transport(self) -> httpx2.MockTransport:
        async def handle(request: httpx2.Request) -> httpx2.Response:
            self.fetches.append(str(request.url))
            if not self.jwks_up:
                return httpx2.Response(503)
            keys = await self.issuer.jwks()
            return httpx2.Response(200, json=keys, headers={"cache-control": "public, max-age=60"})

        return httpx2.MockTransport(handle)

    def verifier(self, *, clock: Callable[[], float] | None = None) -> JwksVerifier:
        now = [0.0]
        return JwksVerifier(
            jwks_url=JWKS_URL,
            issuer=ISSUER,
            audience="mcp-gateway",
            client=httpx2.AsyncClient(transport=self.transport()),
            clock=clock or (lambda: now[0]),
        )


def make_issuer(
    key_dir: Path, clock: Callable[[], datetime] = utc_now, *, issuer: str = ISSUER
) -> LocalCredentialIssuer:
    policy = RotationPolicy(
        rotate_every=timedelta(days=7),
        publish_ahead=timedelta(minutes=10),
        max_token_ttl=timedelta(hours=13),
    )
    return LocalCredentialIssuer(key_dir, issuer=issuer, policy=policy, clock=clock)


@pytest.fixture
def tokens(tmp_path: Path) -> Tokens:
    key_dir = tmp_path / "keys"
    key_dir.mkdir(mode=0o700)
    return Tokens(make_issuer(key_dir), tmp_path)
