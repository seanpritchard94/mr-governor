"""The Bridge's ``HttpPost`` over an ``httpx2`` client."""

from __future__ import annotations

from collections.abc import Mapping

import httpx2

from governor_core.model_bridge import HttpReply, TransportError

__all__ = ["Httpx2Post"]


class Httpx2Post:
    """POSTs through a shared ``httpx2.AsyncClient`` and never retries."""

    def __init__(self, http: httpx2.AsyncClient) -> None:
        self._http = http

    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> HttpReply:
        try:
            response = await self._http.post(url, content=body, headers=dict(headers))
        except httpx2.HTTPError as exc:
            raise TransportError(str(exc) or type(exc).__name__) from exc
        return HttpReply(
            status=response.status_code, content=response.content, headers=dict(response.headers)
        )
