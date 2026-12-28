"""The engine's provenance registrar: guard-service's provenance API over HTTPS (plan 6.1).

``PUT /v1/provenance`` with the visit's ``sub``, its instruction section texts
and its deadline; ``POST /v1/provenance/release`` when the visit ends. Only
the engine and the gateway share a network with guard-service (plan 2.5), so
the worker cannot register anything. A failure raises; the workflow engine
logs it and carries on, because without a registration guard-service screens
every section, which opens nothing (``governor_core.engine.provenance``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import httpx2

from governor_core.types.json import JsonObject

__all__ = ["HttpProvenanceRegistrar", "ProvenanceError"]


class ProvenanceError(Exception):
    """guard-service did not take the registration."""


class HttpProvenanceRegistrar:
    def __init__(self, client: httpx2.AsyncClient) -> None:
        self._client = client

    async def register(
        self, sub: str, sections: Sequence[str], expires_at: datetime | None
    ) -> None:
        body: JsonObject = {
            "sub": sub,
            "sections": list(sections),
            "expires_at": expires_at.isoformat() if expires_at is not None else None,
        }
        await self._send("PUT", "/v1/provenance", body)

    async def release(self, sub: str) -> None:
        await self._send("POST", "/v1/provenance/release", {"sub": sub})

    async def _send(self, method: str, path: str, body: JsonObject) -> None:
        try:
            response = await self._client.request(method, path, json=body)
        except httpx2.HTTPError as exc:
            raise ProvenanceError(f"guard-service is unreachable: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise ProvenanceError(f"guard-service answered HTTP {response.status_code}")
