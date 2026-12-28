"""The visit's caller credential, shared by its tool session and its model calls (plan 3.3).

From 3.3 the LLM listener requires the visit's phase token, as the MCP
listener does. A visit has one token, renewed through the engine as it ages
(:class:`~governor_runtime.token_refresh.RefreshingBearer`), so both kinds of
call must send the same, current one: a model call that sent the token the
visit started with would be refused once that token expired (review queue,
7.1 item 6).

:class:`VisitCaller` is created empty for each visit. The visit's session
fills it when it opens (:func:`~governor_agent_worker.wiring.phase_session`),
and the model client asks it for the ``Authorization`` value of every call
(:class:`~governor_core.ports.model.CallerAuth`). The reference runtime opens
the session before its first model call; a model call made before that is
refused, so a missing token never turns into an unauthenticated call.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx2
from pydantic import SecretStr

from governor_core.model_bridge import ModelCallRefused
from governor_runtime.token_refresh import RefreshingBearer

__all__ = ["StaticBearer", "VisitCaller"]


class StaticBearer(httpx2.Auth):
    """The visit's token as it is, for a spec with no refresh endpoint."""

    def __init__(self, token: SecretStr) -> None:
        self._token = token

    @property
    def token(self) -> SecretStr:
        return self._token

    async def refresh_if_due(self) -> None:
        """Nothing to renew."""

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        request.headers["Authorization"] = f"Bearer {self._token.get_secret_value()}"
        yield request


class VisitCaller:
    """One visit's credential: set once by its session, read by its model calls."""

    def __init__(self) -> None:
        self._bearer: RefreshingBearer | StaticBearer | None = None

    def use(self, bearer: RefreshingBearer | StaticBearer) -> None:
        """Hold ``bearer`` for the rest of the visit. A visit has one."""
        if self._bearer is not None and self._bearer is not bearer:
            raise RuntimeError("a visit's caller credential is set once")
        self._bearer = bearer

    async def authorization(self) -> str:
        bearer = self._bearer
        if bearer is None:
            raise ModelCallRefused(
                "the visit's token is not open yet: no model call before the session opens",
                protocol="none",
            )
        await bearer.refresh_if_due()
        return f"Bearer {bearer.token.get_secret_value()}"
