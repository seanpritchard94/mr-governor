"""The ``CredentialIssuer`` port: role-bearing phase tokens and the JWKS (architecture 7.1).

The issuer signs what it is asked to; it decides nothing. The engine decides
when to mint and refresh (only while a phase visit is active, before its
deadline and within its budget). A token names a role, never a tool list,
and its ``deny`` claim can only narrow that role (principle 2). Its
``models`` claim names the model ids the run bound for the bearer (plan 3.3):
the bindings are run configuration, which the engine alone decides, so the
gateway's static policy reads them from the token it verified.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
)

from governor_core.budget import utc_now
from governor_core.fail_mode import FailMode
from governor_core.policy.model import CATALOG_ROLE, check_role_name
from governor_core.policy.names import QualifiedTool
from governor_core.registry import Port
from governor_core.types.ids import RunId
from governor_core.types.json import JsonObject

__all__ = [
    "CREDENTIAL_ISSUER_PORT",
    "CredentialIssuer",
    "IssuedToken",
    "JWKS_MAX_AGE_SECONDS",
    "StubCredentialIssuer",
    "TokenRequest",
]


JWKS_MAX_AGE_SECONDS = 60
"""The ``max-age`` the engine serves its JWKS with: the gateway's shortest
cache lifetime (decision record 0001). An issuer publishes a new key well
before this has passed twice, so every gateway has it before it signs."""


class TokenRequest(BaseModel):
    """What to put in one token. ``sub`` is ``<run_id>/phase-<visit>`` for a phase
    token, and the run's own subject for the engine's token."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    sub: str = Field(min_length=1)
    role: str
    deny: frozenset[QualifiedTool] = frozenset()
    mem_scope: str | None = Field(default=None, min_length=1)
    audience: tuple[str, ...] = Field(min_length=1)
    ttl: timedelta
    models: frozenset[str] = frozenset()
    """The model ids the bearer may call on the LLM listener (plan 3.3): for a
    phase token, the model its phase's tier binds in this run. Empty means
    none: the listener refuses every model call."""

    @field_validator("models")
    @classmethod
    def _model_ids(cls, value: frozenset[str]) -> frozenset[str]:
        if any(not m or m != m.strip() for m in value):
            raise ValueError(
                "a model id in a token is a non-empty string without surrounding spaces"
            )
        return value

    @field_validator("role")
    @classmethod
    def _role(cls, value: str) -> str:
        return value if value == CATALOG_ROLE else check_role_name(value)

    @field_validator("ttl")
    @classmethod
    def _positive(cls, value: timedelta) -> timedelta:
        if value <= timedelta(0):
            raise ValueError("a token's ttl must be positive")
        return value


class IssuedToken(BaseModel):
    """A minted token. The token text is a secret: it never goes into logs or spans."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: SecretStr
    sub: str
    jti: str
    expires_at: AwareDatetime


@runtime_checkable
class CredentialIssuer(Protocol):
    async def mint(self, request: TokenRequest) -> IssuedToken: ...

    async def jwks(self) -> JsonObject:
        """The public key set the gateway verifies tokens against."""
        ...


class StubCredentialIssuer:
    """Issues unsigned placeholder tokens that no gateway accepts, and an empty JWKS."""

    def __init__(self, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._clock = clock
        self.issued: list[TokenRequest] = []

    async def mint(self, request: TokenRequest) -> IssuedToken:
        self.issued.append(request)
        jti = uuid4().hex
        return IssuedToken(
            token=SecretStr(f"stub.{jti}"),
            sub=request.sub,
            jti=jti,
            expires_at=self._clock() + request.ttl,
        )

    async def jwks(self) -> JsonObject:
        return {"keys": []}


CREDENTIAL_ISSUER_PORT = Port[CredentialIssuer](name="credential_issuer", fail_mode=FailMode.CLOSED)
"""An authorization port: no "off" mode."""
