"""Entry point ``governor.decisions`` = ``decisions-api``: builds the client from its options.

The client comes wrapped in a circuit breaker, one per loaded client, that
counts :class:`~governor_core.ports.decisions.DecisionUnavailableError` (and
timeouts) but not :class:`~governor_core.ports.decisions.DecisionRequestError`
(decision record 0004). While it is open, calls fail at once with
:class:`~governor_core.decorators.CircuitOpenError`, so the use's fallback
(plan 5.2) applies without waiting on a dead dependency. The caller adds the
``Monitoring`` decorator with ``SpanKind.DECISION`` if it wants spans.

From plan 3.3 the LLM listener requires the caller's token on
``/v1/decisions`` too. Options are static and a token is not, so the token
comes from a file (``token_file``) that the caller's deployment keeps
current; :class:`TokenFileBearer` reads it on every call. A composition root
that holds the token itself builds :class:`DecisionsApiClient` with its own
``auth``.

A missing or empty token file is a configuration error, not an outage: the
call raises :class:`~governor_core.ports.decisions.DecisionRequestError`
before anything is sent. That does not trip the breaker or fall back, and it
propagates whatever the use's fail mode, so a deployment that never delivers
the token fails closed and loudly instead of degrading to the next link or a
fail-open answer. A file that holds a token the gateway refuses is not caught
here, so a deployment should not leave an old token in place across restarts
(the compose stack's ``init`` removes an expired one on every ``up``). The check is per call, not at load, because the token's
writer (the engine) may start after the caller: guard-service starts first in
the compose stack. A token the gateway refuses (HTTP 401, such as an expired
one after the writer stopped) is still a ``DecisionUnavailableError``.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path

import httpx2
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat, PositiveInt

from governor_core.decorators import CircuitBreaker, counts_as_decision_failure, decorate
from governor_core.errors import ConfigurationError
from governor_core.model_catalog import (
    ModelCatalog,
    UnknownModelError,
    default_model_catalog,
    load_model_catalog,
)
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient, DecisionRequestError
from governor_core.registry import AdapterOptions, parse_options
from governor_decisions_api.client import GUARD_TIMEOUT_SECONDS, DecisionsApiClient

__all__ = ["DecisionsApiOptions", "TokenFileBearer", "load"]


class DecisionsApiOptions(BaseModel):
    """``base_url`` is the gateway's LLM listener. No provider key: the gateway holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: HttpUrl
    model: str = Field(default="jev-1.16.0", min_length=1)
    """The decision model bound to this client: an exact version, never an alias (record 0004)."""
    timeout_seconds: PositiveFloat = GUARD_TIMEOUT_SECONDS
    """The whole call's deadline. The guard path's is 1 s (decision record 0004)."""
    breaker_failures: PositiveInt = 5
    """Consecutive failures that open the circuit breaker."""
    breaker_reset_seconds: PositiveFloat = 30.0
    """How long the breaker stays open before it lets one trial call through."""
    ca_bundle: str | None = Field(default=None, min_length=1)
    """A CA bundle path, such as the compose stack's development CA; else the system store."""
    model_catalog: str | None = Field(default=None, min_length=1)
    """A model catalog file in place of the core's default: the one the engine reads."""
    token_file: str | None = Field(default=None, min_length=1)
    """A file holding the caller's token for the LLM listener, read on every call (plan 3.3).

    Missing or empty at call time, the call raises ``DecisionRequestError``."""


class TokenFileBearer(httpx2.Auth):
    """Sends the token in ``path`` as a bearer token, read afresh for every request.

    A missing, unreadable or empty file raises :class:`DecisionRequestError`
    and sends nothing (see the module docstring). The token is never logged.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        try:
            token = self._path.read_text("utf-8").strip()
        except OSError as exc:
            raise DecisionRequestError(
                f"cannot read the decision token file {str(self._path)!r}: {exc.strerror}"
            ) from exc
        if not token:
            raise DecisionRequestError(f"the decision token file {str(self._path)!r} is empty")
        request.headers["Authorization"] = f"Bearer {token}"
        yield request


def load(options: AdapterOptions) -> DecisionClient:
    parsed = parse_options(DecisionsApiOptions, options)
    catalog = (
        default_model_catalog() if parsed.model_catalog is None else _catalog(parsed.model_catalog)
    )
    http = httpx2.AsyncClient(
        timeout=httpx2.Timeout(parsed.timeout_seconds),
        verify=parsed.ca_bundle if parsed.ca_bundle is not None else True,
    )
    try:
        client = DecisionsApiClient(
            str(parsed.base_url),
            http,
            model=parsed.model,
            timeout_seconds=parsed.timeout_seconds,
            catalog=catalog,
            auth=None if parsed.token_file is None else TokenFileBearer(Path(parsed.token_file)),
        )
    except UnknownModelError as exc:
        raise ConfigurationError(str(exc)) from exc
    breaker = CircuitBreaker(
        failure_threshold=parsed.breaker_failures,
        reset_after=parsed.breaker_reset_seconds,
        is_failure=counts_as_decision_failure,
    )
    return decorate(client, breaker, port=DECISIONS_PORT.name)


def _catalog(path: str) -> ModelCatalog:
    try:
        return load_model_catalog(Path(path))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot read the model catalog {path!r}: {exc}") from exc
