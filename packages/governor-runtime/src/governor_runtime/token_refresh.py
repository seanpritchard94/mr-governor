"""The worker's side of phase-token refresh (plan 2.1).

A phase token lives minutes. :class:`RefreshingBearer` sends the current
token on every request to the gateway and, once half of its lifetime has
passed, first asks the engine's refresh endpoint for a new one, presenting
the current token as its bearer token. The engine decides whether to renew
(only for the open visit, before its deadline, within its budget); the
worker only asks. When the engine refuses, the worker stops asking and keeps
the token it has, which then expires: the gateway refuses the next call, and
the visit ends as any refused call ends it. A network failure is retried on
a later request, after a short pause.

The token text never reaches a log: only the refusal's reason does.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Callable
from datetime import datetime, timedelta

import anyio
import httpx2
from pydantic import SecretStr, ValidationError

from governor_core.budget import utc_now
from governor_core.engine.tokens import TokenRefreshResponse

__all__ = ["RETRY_AFTER", "RefreshingBearer"]

_log = logging.getLogger(__name__)

RETRY_AFTER = timedelta(seconds=5)
"""How long to wait after a refresh that failed on the network before trying again."""


class RefreshingBearer(httpx2.Auth):
    """Bearer authentication with the visit's phase token, renewed through the engine.

    ``client`` sends the refresh requests (to ``refresh_url``); it is not the
    client this auth is attached to, so a refusal by the engine is never
    taken for one by the gateway.
    """

    def __init__(
        self,
        token: SecretStr,
        *,
        expires_at: datetime,
        refresh_url: str,
        client: httpx2.AsyncClient,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._token = token
        self._expires_at = expires_at
        self._refresh_url = refresh_url
        self._client = client
        self._clock = clock
        self._due = self._halfway(clock(), expires_at)
        self._refused = False
        self._lock = anyio.Lock()

    @property
    def token(self) -> SecretStr:
        return self._token

    @property
    def expires_at(self) -> datetime:
        return self._expires_at

    @property
    def refused(self) -> bool:
        """Whether the engine refused to renew the token (it stops asking)."""
        return self._refused

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        await self.refresh_if_due()
        request.headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        yield request

    async def refresh_if_due(self) -> None:
        if not self._is_due():
            return
        async with self._lock:
            if self._is_due():  # another request may have renewed it meanwhile
                await self._refresh()

    def _is_due(self) -> bool:
        return not self._refused and self._clock() >= self._due

    async def _refresh(self) -> None:
        now = self._clock()
        try:
            response = await self._client.post(
                self._refresh_url,
                headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
            )
        except httpx2.HTTPError as exc:
            _log.warning("Token refresh failed (%s); retrying later", type(exc).__name__)
            self._due = now + RETRY_AFTER
            return
        if response.status_code in (401, 403):
            self._refused = True
            _log.warning(
                "The engine refused to renew the phase token (HTTP %d, %s)",
                response.status_code,
                _reason(response),
            )
            return
        try:
            response.raise_for_status()
            renewed = TokenRefreshResponse.model_validate_json(response.content)
        except (httpx2.HTTPStatusError, ValidationError) as exc:
            _log.warning("Token refresh failed (%s); retrying later", type(exc).__name__)
            self._due = now + RETRY_AFTER
            return
        self._token = renewed.token
        self._expires_at = renewed.expires_at
        self._due = self._halfway(now, renewed.expires_at)

    @staticmethod
    def _halfway(start: datetime, expires_at: datetime) -> datetime:
        return start + (expires_at - start) / 2


def _reason(response: httpx2.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return "no reason given"
    reason = body.get("reason") if isinstance(body, dict) else None
    return str(reason) if reason is not None else "no reason given"
