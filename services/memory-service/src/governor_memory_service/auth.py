"""Verifying the token the gateway forwards (architecture 7.5, plan 4.1).

memory-service does not trust the gateway's word for who is calling: it
checks the forwarded token itself, against the engine's JWKS, and takes the
memory scope from its ``mem_scope`` claim. The checks are the gateway's:
RS256 only, a ``kid`` the JWKS publishes, the engine as issuer, the gateway
audience (the token was minted for the gateway and forwarded unchanged), and
an unexpired ``exp``. A token that fails any of them is refused.

The JWKS is fetched over HTTPS and cached for the ``max-age`` the engine
serves (60 s, :data:`~governor_core.ports.credentials.JWKS_MAX_AGE_SECONDS`).
A token signed with a key the cache does not hold triggers one early
refetch, at most every ``refetch_interval`` seconds, so a newly published
key is seen at once and a flood of bad ``kid`` values cannot hammer the
engine. A JWKS that cannot be fetched refuses every token (fail closed).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from typing import Annotated, Protocol, runtime_checkable

import httpx2
import jwt
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from governor_core.memory import MAX_MEM_SCOPE
from governor_core.ports.credentials import JWKS_MAX_AGE_SECONDS
from governor_core.types.ids import RunId

__all__ = [
    "ALGORITHM",
    "JwksVerifier",
    "MemoryClaims",
    "TokenError",
    "TokenVerifier",
    "bearer_token",
]

ALGORITHM = "RS256"
"""The only algorithm accepted, as identity-local signs and the gateway verifies (record 0011)."""

_MAX_AGE = re.compile(r"max-age=(\d+)")
_BEARER = re.compile(r"Bearer ([A-Za-z0-9._~+/=-]+)")

type Clock = Callable[[], float]
type MemScope = Annotated[str, StringConstraints(min_length=1, max_length=MAX_MEM_SCOPE)]


class TokenError(Exception):
    """The token is missing, malformed, or fails a check. The message names which."""


class MemoryClaims(BaseModel):
    """The claims memory-service reads from a verified token."""

    # extra="ignore": the token carries claims this service does not use (deny, aud, ...).
    model_config = ConfigDict(extra="ignore", frozen=True)

    sub: str = Field(min_length=1)
    run_id: RunId
    role: str = Field(min_length=1)
    mem_scope: MemScope | None = None
    jti: str | None = None


@runtime_checkable
class TokenVerifier(Protocol):
    """Turns a bearer token into verified claims, or raises :class:`TokenError`."""

    async def verify(self, token: str) -> MemoryClaims: ...


def bearer_token(header: str | None) -> str:
    """The token in an ``Authorization: Bearer <token>`` header."""
    if not header:
        raise TokenError("no bearer token")
    match = _BEARER.fullmatch(header.strip())
    if match is None:
        raise TokenError("the Authorization header is not a bearer token")
    return match.group(1)


class _Cached(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    keys: dict[str, jwt.PyJWK]
    fetched_at: float
    max_age: float


class JwksVerifier:
    """Verifies RS256 tokens against a JWKS fetched over HTTPS."""

    def __init__(
        self,
        *,
        jwks_url: str,
        issuer: str,
        audience: str,
        client: httpx2.AsyncClient,
        clock: Clock,
        refetch_interval: float = 10.0,
        max_cache: float = 15 * 60,
    ) -> None:
        self._url = jwks_url
        self._issuer = issuer
        self._audience = audience
        self._client = client
        self._clock = clock
        self._refetch_interval = refetch_interval
        self._max_cache = max_cache
        self._cached: _Cached | None = None
        self._last_attempt: float | None = None
        self._lock = asyncio.Lock()

    async def verify(self, token: str) -> MemoryClaims:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise TokenError(f"the token is malformed: {exc}") from exc
        if header.get("alg") != ALGORITHM:
            raise TokenError(f"the token is not signed with {ALGORITHM}")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise TokenError("the token has no kid")
        key = await self._key(kid)
        try:
            claims = jwt.decode(
                token,
                key=key,
                algorithms=[ALGORITHM],
                audience=self._audience,
                issuer=self._issuer,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise TokenError(f"the token was refused: {exc}") from exc
        try:
            return MemoryClaims.model_validate(claims)
        except ValidationError as exc:
            raise TokenError(f"the token's claims are not a memory caller's: {exc}") from exc

    async def _key(self, kid: str) -> jwt.PyJWK:
        async with self._lock:
            now = self._clock()
            cached = self._cached
            fresh = cached is not None and now - cached.fetched_at < cached.max_age
            if cached is not None and fresh and kid in cached.keys:
                return cached.keys[kid]
            # A stale cache, or an unknown kid: fetch again, but never more
            # often than the interval, whether the last attempt worked or not.
            last = self._last_attempt
            if last is None or now - last >= self._refetch_interval:
                self._last_attempt = now
                cached = await self._fetch(now)
                self._cached = cached
                fresh = True
            if cached is None or not fresh or kid not in cached.keys:
                raise TokenError(f"no published key has kid {kid!r}")
            return cached.keys[kid]

    async def _fetch(self, now: float) -> _Cached:
        try:
            response = await self._client.get(self._url)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("the JWKS is not a JSON object")
            jwk_set = jwt.PyJWKSet.from_dict(body)
        except (httpx2.HTTPError, ValueError, jwt.PyJWTError) as exc:
            # Fail closed: no key set, no verified token.
            raise TokenError(f"the JWKS at {self._url} could not be read: {exc}") from exc
        match = _MAX_AGE.search(response.headers.get("cache-control", ""))
        max_age = float(match.group(1)) if match else float(JWKS_MAX_AGE_SECONDS)
        keys = {k.key_id: k for k in jwk_set.keys if k.key_id}
        return _Cached(
            keys=keys,
            fetched_at=now,
            max_age=max(self._refetch_interval, min(max_age, self._max_cache)),
        )
