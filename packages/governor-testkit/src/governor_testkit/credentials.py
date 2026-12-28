"""A fake ``CredentialIssuer`` whose tokens the fake gateway can read.

The real issuer signs JWTs that agentgateway verifies against its JWKS. The
fake keeps each minted token's claims in memory instead, and
:class:`~governor_testkit.gateway.FakeGateway` asks it for them, so a test
can run the real path: the engine mints a phase token, the worker opens a
session with it, and the gateway decides by the token's role, ``deny``
overlay and ``run_id``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, SecretStr

from governor_core.budget import utc_now
from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import IssuedToken, TokenRequest
from governor_core.types.json import JsonObject

__all__ = ["FakeCredentialIssuer", "TokenClaims"]


class TokenClaims(BaseModel):
    """The claims the gateway reads from a token (architecture 7.1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sub: str
    jti: str
    run_id: str
    role: str
    deny: frozenset[QualifiedTool] = frozenset()
    mem_scope: str | None = None
    audience: tuple[str, ...] = ()
    models: frozenset[str] = frozenset()
    expires_at: AwareDatetime

    @classmethod
    def of(cls, request: TokenRequest, *, jti: str, expires_at: datetime) -> TokenClaims:
        return cls(
            sub=request.sub,
            jti=jti,
            run_id=request.run_id,
            role=request.role,
            deny=request.deny,
            mem_scope=request.mem_scope,
            audience=request.audience,
            models=request.models,
            expires_at=expires_at,
        )


class FakeCredentialIssuer:
    """Mints opaque tokens and remembers their claims. ``clock`` is injectable."""

    def __init__(self, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._clock = clock
        self._claims: dict[str, TokenClaims] = {}
        self.issued: list[TokenClaims] = []

    async def mint(self, request: TokenRequest) -> IssuedToken:
        jti = uuid4().hex
        claims = TokenClaims.of(request, jti=jti, expires_at=self._clock() + request.ttl)
        text = f"fake.{jti}"
        self._claims[text] = claims
        self.issued.append(claims)
        return IssuedToken(
            token=SecretStr(text), sub=claims.sub, jti=jti, expires_at=claims.expires_at
        )

    async def jwks(self) -> JsonObject:
        # The fake signs nothing, so it publishes no keys.
        return {"keys": []}

    def claims(self, token: SecretStr | str) -> TokenClaims | None:
        """The claims of a token this issuer minted, or ``None``. Expiry is the gateway's check."""
        text = token.get_secret_value() if isinstance(token, SecretStr) else token
        return self._claims.get(text)

    def now(self) -> datetime:
        return self._clock()
