"""The ``CredentialIssuer`` contract, against an issuer on a temporary key directory."""

from datetime import timedelta
from pathlib import Path

import pytest

from governor_core.ports.credentials import CredentialIssuer
from governor_identity_local import LocalCredentialIssuer, RotationPolicy
from governor_testkit.contracts.credentials import CredentialIssuerContract

POLICY = RotationPolicy(
    rotate_every=timedelta(days=7),
    publish_ahead=timedelta(minutes=10),
    max_token_ttl=timedelta(hours=13),
)


class TestLocalCredentialIssuer(CredentialIssuerContract):
    @pytest.fixture
    def issuer(self, tmp_path: Path) -> CredentialIssuer:
        return LocalCredentialIssuer(tmp_path, issuer="https://engine.mrg.local", policy=POLICY)
