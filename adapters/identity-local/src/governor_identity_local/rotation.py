"""Key rotation with overlapping keys, as pure functions over key records.

The gateway caches the JWKS (decision record 0001: the response's
``max-age``, at least 60 s, or 15 minutes without one) and does not refetch
it when a token names an unknown ``kid``. So a key is published at least
``publish_ahead`` before it signs anything, and kept in the JWKS for
``max_token_ttl`` after a newer key takes over, until every token it signed
has expired (review queue, spikes S1 and S2, item 8).

A key's life: created, published from creation; signs from ``active_from``
until the next key's ``active_from``; retired (dropped from the JWKS and
deleted) once ``max_token_ttl`` has passed since then.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

__all__ = ["KeyRecord", "RotationPlan", "RotationPolicy", "plan_rotation", "signing_key"]


class KeyRecord(BaseModel):
    """One signing key's metadata. The private key lives beside it on the volume."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kid: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    created_at: AwareDatetime
    active_from: AwareDatetime

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.active_from < self.created_at:
            raise ValueError("a key cannot sign before it exists")
        return self


class RotationPolicy(BaseModel):
    """``rotate_every``: how long each key signs. ``publish_ahead``: how long a new
    key is published before it signs, longer than the JWKS cache lifetime.
    ``max_token_ttl``: the longest token the issuer mints, so how long a
    replaced key stays published."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rotate_every: timedelta
    publish_ahead: timedelta
    max_token_ttl: timedelta

    @model_validator(mode="after")
    def _positive(self) -> Self:
        for name in ("rotate_every", "publish_ahead", "max_token_ttl"):
            if getattr(self, name) <= timedelta(0):
                raise ValueError(f"{name} must be positive")
        if self.publish_ahead >= self.rotate_every:
            raise ValueError("publish_ahead must be shorter than rotate_every")
        return self


@dataclass(frozen=True, slots=True)
class RotationPlan:
    """What to do now: create a key that signs from ``create_active_from`` (if
    set), and retire the keys in ``retire``."""

    create_active_from: datetime | None
    retire: tuple[str, ...]


def signing_key(records: Sequence[KeyRecord], now: datetime) -> KeyRecord | None:
    """The key that signs at ``now``: the latest one whose ``active_from`` has come."""
    active = [r for r in records if r.active_from <= now]
    return max(active, key=lambda r: (r.active_from, r.created_at), default=None)


def plan_rotation(
    records: Sequence[KeyRecord], now: datetime, policy: RotationPolicy
) -> RotationPlan:
    """The rotation step for ``now``.

    - With no key at all (a fresh volume), create one that signs at once:
      no gateway can have cached a key set that lacks it yet.
    - With no key pending, create one when the signing key is due to be
      replaced within ``publish_ahead``; it signs ``publish_ahead`` from now.
    - Retire every key that a newer key replaced ``max_token_ttl`` or more ago.
      A key that has not signed yet is never retired.
    """
    if not records:
        return RotationPlan(create_active_from=now, retire=())
    ordered = sorted(records, key=lambda r: (r.active_from, r.created_at))
    current = signing_key(ordered, now)
    pending = [r for r in ordered if r.active_from > now]
    create: datetime | None = None
    if not pending and (
        current is None or now >= current.active_from + policy.rotate_every - policy.publish_ahead
    ):
        create = now + policy.publish_ahead
    retire: list[str] = []
    for older, newer in zip(ordered, ordered[1:], strict=False):
        if newer.active_from <= now and now - newer.active_from >= policy.max_token_ttl:
            retire.append(older.kid)
    return RotationPlan(create_active_from=create, retire=tuple(retire))
