"""Entry point ``governor.guard`` = ``guard-service``: a :class:`RemoteGuard` from its options."""

from __future__ import annotations

import httpx2
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

from governor_core.registry import AdapterOptions, parse_options
from governor_guard_remote.client import RemoteGuard

__all__ = ["RemoteGuardOptions", "load"]


class RemoteGuardOptions(BaseModel):
    """``url`` is guard-service's HTTPS address (every hop between containers is HTTPS)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(pattern=r"^https://[^/\s]+/?$")
    ca_file: str | None = Field(default=None, min_length=1)
    """The CA bundle that verifies guard-service (the stack's development CA); the system store if unset."""
    timeout_seconds: PositiveFloat = 10.0
    """One check's deadline. guard-service's own request budget is shorter, so it answers first."""


def load(options: AdapterOptions) -> RemoteGuard:
    parsed = parse_options(RemoteGuardOptions, options)
    client = httpx2.AsyncClient(
        base_url=parsed.url.rstrip("/"),
        verify=parsed.ca_file if parsed.ca_file is not None else True,
        timeout=httpx2.Timeout(parsed.timeout_seconds),
        trust_env=False,
    )
    return RemoteGuard(client)
