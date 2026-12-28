"""Entry point ``governor.decisions`` = ``decisions-api``: builds the client from its options.

The client comes wrapped in a circuit breaker, one per loaded client, that
counts :class:`~governor_core.ports.decisions.DecisionUnavailableError` (and
timeouts) but not :class:`~governor_core.ports.decisions.DecisionRequestError`
(decision record 0004). While it is open, calls fail at once with
:class:`~governor_core.decorators.CircuitOpenError`, so the use's fallback
(plan 5.2) applies without waiting on a dead dependency. The caller adds the
``Monitoring`` decorator with ``SpanKind.DECISION`` if it wants spans.
"""

from __future__ import annotations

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
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.registry import AdapterOptions, parse_options
from governor_decisions_api.client import GUARD_TIMEOUT_SECONDS, DecisionsApiClient

__all__ = ["DecisionsApiOptions", "load"]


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
