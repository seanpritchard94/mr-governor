"""Test signing keys, a JWKS and phase tokens for spike S2 (throwaway code; a copy of S1's).

Keys are generated fresh into ``.gen/`` (git-ignored) on every run. Nothing
here is a real credential.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import uuid
from typing import TYPE_CHECKING, Any

import jwt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID
from jwt.algorithms import RSAAlgorithm

if TYPE_CHECKING:
    from pathlib import Path

ISSUER = "https://engine.mrg.local"
AUDIENCE_MCP = "mcp-gateway"
AUDIENCE_LLM = "llm-gateway"
KID = "spike-key-1"
ROGUE_KID = KID  # the rogue key reuses the kid, so only the signature differs


def _new_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _pem(key: rsa.RSAPrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _tls(gen_dir: Path, hostname: str) -> None:
    """A throwaway CA and a server certificate for ``hostname``, so the JWKS is served over HTTPS."""
    certs = gen_dir / "certs"
    certs.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "spike dev CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)]))
        .issuer_name(ca_name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(hostname)]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    (certs / "ca.pem").write_bytes(ca.public_bytes(pem))
    (certs / f"{hostname}.pem").write_bytes(leaf.public_bytes(pem))
    (certs / f"{hostname}-key.pem").write_bytes(
        key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )


def generate(gen_dir: Path) -> None:
    """Write a signing key, a rogue key that is not in the JWKS, the JWKS and its TLS certificate."""
    (gen_dir / "jwks").mkdir(parents=True, exist_ok=True)
    _tls(gen_dir, "jwks")
    key = _new_key()
    rogue = _new_key()
    (gen_dir / "signing.pem").write_bytes(_pem(key))
    (gen_dir / "rogue.pem").write_bytes(_pem(rogue))
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update({"kid": KID, "use": "sig", "alg": "RS256"})
    (gen_dir / "jwks" / "jwks.json").write_text(json.dumps({"keys": [jwk]}, indent=2))


def mint(
    gen_dir: Path,
    *,
    role: str,
    run_id: str,
    phase: int = 1,
    deny: list[str] | None = None,
    ttl: int = 300,
    audience: list[str] | None = None,
    issuer: str = ISSUER,
    rogue: bool = False,
    kid: str = KID,
    extra: dict[str, Any] | None = None,
) -> str:
    """Mint a phase token with the claims in architecture section 7.1."""
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": issuer,
        "aud": audience if audience is not None else [AUDIENCE_MCP, AUDIENCE_LLM],
        "sub": f"{run_id}/phase-{phase}",
        "run_id": run_id,
        "role": role,
        "mem_scope": "data-science:dataset-3f9c",
        "iat": now,
        "exp": now + ttl,
        "jti": str(uuid.uuid4()),
    }
    if deny is not None:
        claims["deny"] = deny
    if extra:
        claims.update(extra)
    pem = (gen_dir / ("rogue.pem" if rogue else "signing.pem")).read_bytes()
    return jwt.encode(claims, pem, algorithm="RS256", headers={"kid": kid})
