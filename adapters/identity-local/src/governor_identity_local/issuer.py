"""The engine-local ``CredentialIssuer``: RS256 JWTs and their JWKS (architecture 7.1).

Tokens carry the claims of section 7.1 (``iss``, ``aud``, ``sub``,
``run_id``, ``role``, ``deny``, ``mem_scope``, ``iat``, ``nbf``, ``exp`` and
``jti``) and a ``kid`` header, which agentgateway requires (decision record
0001). RS256 is the algorithm spike S1 verified against agentgateway v1.8.1.

The signing keys live in a directory on the engine's own volume, which no
other container mounts. Every mint and every JWKS read first applies the
rotation plan (:mod:`governor_identity_local.rotation`), so keys rotate on
the engine's clock with no background task. A request for a token longer
than ``max_token_ttl`` is refused, since a replaced key stays published only
that long.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import SecretStr

from governor_core.budget import utc_now
from governor_core.ports.credentials import IssuedToken, TokenRequest
from governor_core.types.json import JsonObject, JsonValue
from governor_identity_local.keystore import KeyStore, StoredKey
from governor_identity_local.rotation import (
    KeyRecord,
    RotationPolicy,
    plan_rotation,
    signing_key,
)

__all__ = ["ALGORITHM", "LocalCredentialIssuer", "TokenTooLongError"]

ALGORITHM = "RS256"
_KEY_BITS = 2048


class TokenTooLongError(ValueError):
    """The request's ttl is longer than the issuer's ``max_token_ttl``."""


class LocalCredentialIssuer:
    """Signs tokens with the current key in ``key_dir``; ``issuer`` is the ``iss`` claim."""

    def __init__(
        self,
        key_dir: Path,
        *,
        issuer: str,
        policy: RotationPolicy,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if not issuer:
            raise ValueError("the issuer needs an iss value")
        self._store = KeyStore(key_dir)
        self._issuer = issuer
        self._policy = policy
        self._clock = clock
        # The engine mints from its event loop and from the refresh endpoint;
        # a lock keeps a rotation from racing another.
        self._lock = threading.Lock()
        self._keys: dict[str, StoredKey] = {k.record.kid: k for k in self._store.load()}
        self._rotate(self._clock())

    @property
    def policy(self) -> RotationPolicy:
        return self._policy

    async def mint(self, request: TokenRequest) -> IssuedToken:
        if request.ttl > self._policy.max_token_ttl:
            raise TokenTooLongError(
                f"a {request.ttl} token is longer than the issuer's limit of "
                f"{self._policy.max_token_ttl}"
            )
        now = self._clock()
        with self._lock:
            self._rotate(now)
            current = signing_key([k.record for k in self._keys.values()], now)
            if current is None:
                raise RuntimeError("no signing key is active (has the clock gone back?)")
            key = self._keys[current.kid].private_key
        issued_at = int(now.timestamp())
        expires = issued_at + int(request.ttl.total_seconds())
        jti = uuid4().hex
        deny: list[JsonValue] = [str(tool) for tool in sorted(request.deny, key=str)]
        # Always present, like deny: the LLM listener requires it (plan 3.3).
        models: list[JsonValue] = [*sorted(request.models)]
        claims: dict[str, JsonValue] = {
            "iss": self._issuer,
            "aud": list(request.audience),
            "sub": request.sub,
            "run_id": request.run_id,
            "role": request.role,
            "deny": deny,
            "models": models,
            "iat": issued_at,
            "nbf": issued_at,
            "exp": expires,
            "jti": jti,
        }
        if request.mem_scope is not None:
            claims["mem_scope"] = request.mem_scope
        text = jwt.encode(claims, key, algorithm=ALGORITHM, headers={"kid": current.kid})
        return IssuedToken(
            token=SecretStr(text),
            sub=request.sub,
            jti=jti,
            expires_at=datetime.fromtimestamp(expires, tz=now.tzinfo),
        )

    async def jwks(self) -> JsonObject:
        """Every key that is pending, signing or not yet retired."""
        with self._lock:
            self._rotate(self._clock())
            records = sorted(
                (k.record for k in self._keys.values()), key=lambda r: (r.active_from, r.kid)
            )
            keys: list[JsonValue] = [
                self._public_jwk(r.kid, self._keys[r.kid].private_key) for r in records
            ]
        return {"keys": keys}

    def _rotate(self, now: datetime) -> None:
        plan = plan_rotation([k.record for k in self._keys.values()], now, self._policy)
        if plan.create_active_from is not None:
            record = KeyRecord(
                kid=uuid4().hex[:16], created_at=now, active_from=plan.create_active_from
            )
            private_key = rsa.generate_private_key(public_exponent=65537, key_size=_KEY_BITS)
            self._store.add(record, private_key)
            self._keys[record.kid] = StoredKey(record, private_key)
        for kid in plan.retire:
            self._store.remove(kid)
            del self._keys[kid]

    @staticmethod
    def _public_jwk(kid: str, key: rsa.RSAPrivateKey) -> JsonObject:
        jwk: JsonObject = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
        jwk.update({"kid": kid, "use": "sig", "alg": ALGORITHM})
        return jwk
