"""The ``governor.memory`` entry point: ``mem0 = "governor_memory_mem0.loader:load"``."""

from __future__ import annotations

import httpx2
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat

from governor_core.ports.memory import MemoryStore
from governor_core.registry import AdapterOptions, parse_options
from governor_memory_mem0.store import Mem0MemoryStore

__all__ = ["Mem0MemoryStoreOptions", "load"]


class Mem0MemoryStoreOptions(BaseModel):
    """``base_url`` is the Mem0 server (infra/mem0), over HTTPS. No key: the server
    calls no provider, and only memory-service can reach it (decision record 0029)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: HttpUrl
    ca_bundle: str | None = Field(default=None, min_length=1)
    """A CA bundle path, such as the compose stack's development CA; else the system store."""
    timeout_seconds: PositiveFloat = 10.0
    """Each request's deadline. The first search after the server starts loads its models."""
    threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    """The weakest score a recalled hit may have; 0 recalls the nearest ``k``."""


def load(options: AdapterOptions) -> MemoryStore:
    """Build a :class:`Mem0MemoryStore`. It does not call Mem0 here, so a Mem0 that is
    down at start-up costs only the calls made while it is down (each one an error
    the engine's outbox retries)."""
    parsed = parse_options(Mem0MemoryStoreOptions, options)
    http = httpx2.AsyncClient(
        timeout=httpx2.Timeout(parsed.timeout_seconds),
        verify=parsed.ca_bundle if parsed.ca_bundle is not None else True,
        trust_env=False,
    )
    return Mem0MemoryStore(str(parsed.base_url), http, threshold=parsed.threshold)
