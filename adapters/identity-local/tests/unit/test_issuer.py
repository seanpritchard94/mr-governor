"""The local issuer: signed claims the gateway can verify, keys on the volume, rotation."""

from __future__ import annotations

import asyncio
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
import pytest

from governor_core.policy.names import QualifiedTool
from governor_core.ports.credentials import IssuedToken, TokenRequest
from governor_core.types.json import JsonObject
from governor_identity_local import (
    ALGORITHM,
    KeyStoreError,
    LocalCredentialIssuer,
    RotationPolicy,
    TokenTooLongError,
)
from governor_identity_local.loader import load

ISS = "https://engine.mrg.local"
T0 = datetime(2026, 12, 27, 12, tzinfo=UTC)
POLICY = RotationPolicy(
    rotate_every=timedelta(days=7),
    publish_ahead=timedelta(minutes=10),
    max_token_ttl=timedelta(hours=1),
)


class Clock:
    def __init__(self, now: datetime = T0) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def request(ttl: timedelta = timedelta(minutes=5), **changes: object) -> TokenRequest:
    fields: dict[str, object] = {
        "run_id": "run-1",
        "sub": "run-1/phase-0",
        "role": "ds.cleaning",
        "deny": frozenset({QualifiedTool.parse("ds-tools/resample")}),
        "mem_scope": "data-science:abc",
        "audience": ("mcp-gateway", "llm-gateway"),
        "ttl": ttl,
    }
    return TokenRequest.model_validate({**fields, **changes})


def verify(token: IssuedToken, keys: JsonObject, *, at: datetime, audience: str) -> JsonObject:
    """Verify as the gateway does: the JWKS, the ``kid``, issuer, audience and expiry."""
    text = token.token.get_secret_value()
    kid = jwt.get_unverified_header(text)["kid"]
    jwk_set = jwt.PyJWKSet.from_dict(keys)
    signing = next(k for k in jwk_set.keys if k.key_id == kid)
    claims: JsonObject = jwt.decode(
        text,
        signing.key,
        algorithms=[ALGORITHM],
        audience=audience,
        issuer=ISS,
        options={"verify_exp": False, "verify_nbf": False, "verify_iat": False},
    )
    expires = claims["exp"]
    assert isinstance(expires, int) and int(at.timestamp()) < expires
    return claims


def kids(keys: JsonObject) -> list[str]:
    entries = keys["keys"]
    assert isinstance(entries, list)
    found: list[str] = []
    for entry in entries:
        assert isinstance(entry, dict) and isinstance(entry["kid"], str)
        found.append(entry["kid"])
    return found


def make(tmp_path: Path, clock: Clock) -> LocalCredentialIssuer:
    return LocalCredentialIssuer(tmp_path, issuer=ISS, policy=POLICY, clock=clock)


def test_a_token_carries_the_claims_of_section_7_1(tmp_path: Path) -> None:
    clock = Clock()
    issuer = make(tmp_path, clock)
    token = asyncio.run(issuer.mint(request()))
    claims = verify(token, asyncio.run(issuer.jwks()), at=T0, audience="mcp-gateway")
    assert claims["sub"] == "run-1/phase-0" == token.sub
    assert claims["jti"] == token.jti
    assert claims["run_id"] == "run-1"
    assert claims["role"] == "ds.cleaning"
    assert claims["deny"] == ["ds-tools/resample"]
    assert claims["mem_scope"] == "data-science:abc"
    assert claims["aud"] == ["mcp-gateway", "llm-gateway"]
    assert claims["iat"] == claims["nbf"] == int(T0.timestamp())
    assert claims["exp"] == int((T0 + timedelta(minutes=5)).timestamp())
    assert token.expires_at == T0 + timedelta(minutes=5)
    assert claims["models"] == [], "no models claim asked for: the LLM listener refuses every model"
    # The LLM listener's audience verifies too.
    verify(token, asyncio.run(issuer.jwks()), at=T0, audience="llm-gateway")


def test_the_models_claim_names_the_bound_models_sorted(tmp_path: Path) -> None:
    """Plan 3.3: the LLM listener lets a token call only the models it names."""
    issuer = make(tmp_path, Clock())
    token = asyncio.run(issuer.mint(request(models=frozenset({"m-2", "m-1"}))))
    claims = verify(token, asyncio.run(issuer.jwks()), at=T0, audience="llm-gateway")
    assert claims["models"] == ["m-1", "m-2"]


def test_an_empty_deny_and_no_memory_scope(tmp_path: Path) -> None:
    issuer = make(tmp_path, Clock())
    token = asyncio.run(issuer.mint(request(deny=frozenset(), mem_scope=None)))
    claims = verify(token, asyncio.run(issuer.jwks()), at=T0, audience="mcp-gateway")
    assert claims["deny"] == []
    assert "mem_scope" not in claims


def test_another_audience_or_a_foreign_key_does_not_verify(tmp_path: Path) -> None:
    issuer = make(tmp_path, Clock())
    token = asyncio.run(issuer.mint(request(audience=("mcp-gateway",))))
    keys = asyncio.run(issuer.jwks())
    with pytest.raises(jwt.InvalidAudienceError):
        verify(token, keys, at=T0, audience="llm-gateway")
    (tmp_path / "other").mkdir()
    other = make(tmp_path / "other", Clock())
    with pytest.raises(StopIteration):  # its kid is not in the other key set
        verify(token, asyncio.run(other.jwks()), at=T0, audience="mcp-gateway")


def test_a_token_longer_than_the_limit_is_refused(tmp_path: Path) -> None:
    issuer = make(tmp_path, Clock())
    with pytest.raises(TokenTooLongError):
        asyncio.run(issuer.mint(request(ttl=POLICY.max_token_ttl + timedelta(seconds=1))))


def test_the_jwks_has_public_keys_only(tmp_path: Path) -> None:
    issuer = make(tmp_path, Clock())
    keys = asyncio.run(issuer.jwks())["keys"]
    assert isinstance(keys, list) and len(keys) == 1
    jwk = keys[0]
    assert isinstance(jwk, dict)
    assert jwk["kty"] == "RSA" and jwk["alg"] == ALGORITHM and jwk["use"] == "sig"
    assert jwk["kid"]
    assert not {"d", "p", "q", "dp", "dq", "qi"} & set(jwk)


def test_keys_persist_across_restarts_and_are_private(tmp_path: Path) -> None:
    clock = Clock()
    first = asyncio.run(make(tmp_path, clock).jwks())
    again = make(tmp_path, clock)
    assert asyncio.run(again.jwks()) == first
    token = asyncio.run(again.mint(request()))
    verify(token, first, at=T0, audience="mcp-gateway")
    for path in tmp_path.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path.name


def test_rotation_publishes_ahead_and_keeps_the_old_key_for_a_token_lifetime(
    tmp_path: Path,
) -> None:
    clock = Clock()
    issuer = make(tmp_path, clock)
    old_token = asyncio.run(issuer.mint(request(ttl=POLICY.max_token_ttl)))
    old_kid = jwt.get_unverified_header(old_token.token.get_secret_value())["kid"]

    # Ten minutes before the switch, the next key is published but does not sign.
    clock.now = T0 + POLICY.rotate_every - POLICY.publish_ahead
    keys = asyncio.run(issuer.jwks())
    published = kids(keys)
    assert len(published) == 2 and published[0] == old_kid
    still_old = asyncio.run(issuer.mint(request()))
    assert jwt.get_unverified_header(still_old.token.get_secret_value())["kid"] == old_kid

    # From the switch the new key signs, and a token signed just before still verifies.
    clock.now = T0 + POLICY.rotate_every - timedelta(seconds=1)
    late_old = asyncio.run(issuer.mint(request(ttl=POLICY.max_token_ttl)))
    assert jwt.get_unverified_header(late_old.token.get_secret_value())["kid"] == old_kid
    clock.now += timedelta(seconds=1)
    new = asyncio.run(issuer.mint(request()))
    new_kid = jwt.get_unverified_header(new.token.get_secret_value())["kid"]
    assert new_kid == published[1]
    verify(late_old, asyncio.run(issuer.jwks()), at=clock.now, audience="mcp-gateway")

    # Once every token the old key signed has expired, it leaves the JWKS and the volume.
    clock.now = T0 + POLICY.rotate_every + POLICY.max_token_ttl
    keys = asyncio.run(issuer.jwks())
    assert kids(keys) == [new_kid]
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{new_kid}.json", f"{new_kid}.pem"]


def test_a_damaged_volume_stops_the_issuer(tmp_path: Path) -> None:
    make(tmp_path, Clock())
    record = next(tmp_path.glob("*.json"))
    record.write_text("{not json")
    with pytest.raises(KeyStoreError, match="cannot load signing key"):
        make(tmp_path, Clock())


def test_a_crash_between_writes_leaves_no_half_key(tmp_path: Path) -> None:
    (tmp_path / ".tmp-abc.pem").write_text("partial")
    (tmp_path / "orphan.pem").write_text("a key with no record")
    issuer = make(tmp_path, Clock())
    assert len(kids(asyncio.run(issuer.jwks()))) == 1
    assert not (tmp_path / ".tmp-abc.pem").exists()
    assert not (tmp_path / "orphan.pem").exists()


def test_the_loader(tmp_path: Path) -> None:
    issuer = load({"key_dir": str(tmp_path), "issuer": ISS})
    assert isinstance(issuer, LocalCredentialIssuer)
    with pytest.raises(ValueError, match="twice the JWKS max-age"):
        load({"key_dir": str(tmp_path), "issuer": ISS, "publish_ahead_seconds": 120})
    with pytest.raises(KeyStoreError, match="not a directory"):
        load({"key_dir": str(tmp_path / "missing"), "issuer": ISS})
