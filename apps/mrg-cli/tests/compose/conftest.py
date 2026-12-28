"""Shared by the compose layer's tests: tokens signed with the engine's own key.

The gateway verifies only signature and claims, so a token minted this way is
what the engine would mint with those claims (plan 2.6). The security suite
mints tokens the gateway must refuse; the stack test mints a phase token for
its wire probe (plan 3.3: the LLM listener requires one).
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from typing import Any

import pytest

STACK = os.environ.get("MRG_STACK", "mrg")
TAG = os.environ.get("MRG_TAG", "dev")

# Any: claims are JSON values of any shape.
type Json = Any

# Run in a one-off engine container with the engine's key volume mounted
# read-only (so no rotation can be written). Signs each spec's claims with the
# engine's current signing key, or with a key nobody published under the same
# kid ("stranger").
_MINT = """
import json, sys, time, uuid
from datetime import UTC, datetime
from pathlib import Path
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from governor_identity_local.keystore import KeyStore
from governor_identity_local.rotation import signing_key
specs = json.load(sys.stdin)
keys = {k.record.kid: k for k in KeyStore(Path("/keys")).load()}
current = signing_key([k.record for k in keys.values()], datetime.now(UTC))
stranger = rsa.generate_private_key(public_exponent=65537, key_size=2048)
out = {}
for name, spec in specs.items():
    now = int(time.time())
    claims = {"iss": "https://engine:8443", "aud": ["mcp-gateway", "llm-gateway"], "iat": now,
              "nbf": now, "exp": now + 300, "jti": uuid.uuid4().hex, "deny": []}
    claims.update(spec["claims"])
    claims = {k: v for k, v in claims.items() if v is not None}
    key = stranger if spec.get("stranger") else keys[current.kid].private_key
    out[name] = jwt.encode(claims, key, algorithm="RS256", headers={"kid": current.kid})
print(json.dumps(out))
"""


def mint_tokens(specs: dict[str, Json]) -> dict[str, str]:
    """``{name: {"claims": {...}, "stranger": bool}}`` to ``{name: token}``."""
    done = subprocess.run(
        [
            "docker", "run", "--rm", "-i", "--network", "none", "--user", "10001:10001",
            "--volume", f"{STACK}_engine-keys:/keys:ro", "--entrypoint", "python",
            f"mr-governor/engine:{TAG}", "-c", _MINT,
        ],
        input=json.dumps(specs), capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    tokens: dict[str, str] = json.loads(done.stdout)
    return tokens


@pytest.fixture
def mint() -> Callable[[dict[str, Json]], dict[str, str]]:
    return mint_tokens
