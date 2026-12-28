"""The ``governor.credential_issuer`` entry point: ``local = "governor_identity_local.loader:load"``."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from governor_core.ports.credentials import JWKS_MAX_AGE_SECONDS, CredentialIssuer
from governor_core.registry import AdapterOptions, parse_options
from governor_identity_local.issuer import LocalCredentialIssuer
from governor_identity_local.rotation import RotationPolicy

__all__ = ["LocalIssuerOptions", "load"]


class LocalIssuerOptions(BaseModel):
    """``key_dir``: the engine's key volume. ``issuer``: the ``iss`` claim, which
    the gateway's ``jwtAuth`` expects. Rotation: each key signs for
    ``rotate_every_seconds``, is published ``publish_ahead_seconds`` before it
    signs, and tokens live at most ``max_token_ttl_seconds`` (the engine token
    is the longest)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key_dir: str = Field(min_length=1)
    issuer: str = Field(min_length=1)
    rotate_every_seconds: PositiveInt = 7 * 24 * 3600
    publish_ahead_seconds: PositiveInt = 10 * 60
    max_token_ttl_seconds: PositiveInt = 13 * 3600


def load(options: AdapterOptions) -> CredentialIssuer:
    """Build a :class:`LocalCredentialIssuer`. The key directory must exist.

    The issuer is an authorization port and fails closed, so a missing key
    volume, an unreadable key or a ``publish_ahead`` no longer than the JWKS
    cache lifetime stops the engine at start.
    """
    parsed = parse_options(LocalIssuerOptions, options)
    if parsed.publish_ahead_seconds <= 2 * JWKS_MAX_AGE_SECONDS:
        raise ValueError(
            f"publish_ahead_seconds must be more than twice the JWKS max-age "
            f"({JWKS_MAX_AGE_SECONDS} s), so every gateway sees a key before it signs"
        )
    policy = RotationPolicy(
        rotate_every=timedelta(seconds=parsed.rotate_every_seconds),
        publish_ahead=timedelta(seconds=parsed.publish_ahead_seconds),
        max_token_ttl=timedelta(seconds=parsed.max_token_ttl_seconds),
    )
    return LocalCredentialIssuer(Path(parsed.key_dir), issuer=parsed.issuer, policy=policy)
