"""Entry point ``governor.decisions`` = ``llm-judge``: builds the judge from its options.

The judge needs a chat model. ``client`` selects a ``governor.model`` adapter
by name, with that adapter's own options (for example ``anthropic`` with the
gateway's LLM listener as ``base_url``), and the loader builds it through the
model port's registry, from installed entry points. So this adapter imports
no other adapter, and it never holds a provider key: the model adapters take
none, and the gateway holds it.

As with ``decisions-api``, the judge comes wrapped in a circuit breaker, one
per loaded client, that counts
:class:`~governor_core.ports.decisions.DecisionUnavailableError` and not
:class:`~governor_core.ports.decisions.DecisionRequestError`. The caller adds
the ``Monitoring`` decorator with ``SpanKind.DECISION`` if it wants spans,
and builds the fallback chain
(:class:`~governor_core.decorators.DecisionFallback`) around it.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from governor_core.config import AdapterSelection
from governor_core.decorators import CircuitBreaker, counts_as_decision_failure, decorate
from governor_core.errors import ConfigurationError
from governor_core.model_catalog import (
    ModelCatalog,
    ModelKind,
    UnknownModelError,
    default_model_catalog,
    load_model_catalog,
)
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.ports.model import MODEL_PORT, ModelClient
from governor_core.registry import (
    AdapterOptions,
    EntryPointSource,
    Registry,
    installed_entry_points,
    parse_options,
)
from governor_decisions_llm_judge.client import (
    DEFAULT_JUDGE_MODEL,
    JUDGE_TIMEOUT_SECONDS,
    LlmJudgeDecisionClient,
)

__all__ = ["LlmJudgeOptions", "build", "load"]


class LlmJudgeOptions(BaseModel):
    """No provider key: ``client`` reaches the gateway's LLM listener, which holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    client: AdapterSelection
    """The chat model adapter (``governor.model``) and its options."""
    model: str = Field(default=DEFAULT_JUDGE_MODEL, min_length=1)
    """The chat model the judge binds: a priced ``chat`` model in the catalog."""
    timeout_seconds: PositiveFloat = JUDGE_TIMEOUT_SECONDS
    """The whole call's deadline."""
    max_tokens: PositiveInt = 1024
    breaker_failures: PositiveInt = 5
    """Consecutive failures that open the circuit breaker."""
    breaker_reset_seconds: PositiveFloat = 30.0
    """How long the breaker stays open before it lets one trial call through."""
    model_catalog: str | None = Field(default=None, min_length=1)
    """A model catalog file in place of the core's default: the one the engine reads.

    Also given to the ``client`` adapter as its ``model_catalog``, so the
    judge's model is priced from the same list. If only the client's options
    name a catalog, the judge reads that one; two different catalogs stop
    start-up."""


def load(options: AdapterOptions) -> DecisionClient:
    return build(options)


def build(
    options: AdapterOptions, *, entry_points: EntryPointSource = installed_entry_points
) -> DecisionClient:
    """:func:`load`, with the model adapters' entry points injectable for tests."""
    parsed = parse_options(LlmJudgeOptions, options)
    # The model client prices the judge's calls, so both read one catalog:
    # the judge's, else the one the client's options name, else the default.
    client_options = dict(parsed.client.options)
    named = client_options.get("model_catalog")
    if parsed.model_catalog is not None and named is not None and named != parsed.model_catalog:
        raise ConfigurationError(
            f"the judge's model_catalog {parsed.model_catalog!r} differs from its client's "
            f"{named!r}; name one catalog"
        )
    path = parsed.model_catalog if parsed.model_catalog is not None else named
    if path is not None and not isinstance(path, str):
        raise ConfigurationError(f"the client's model_catalog must be a path, not {path!r}")
    if path is not None:
        # A model adapter that takes no catalog option stops start-up.
        client_options["model_catalog"] = path
    catalog = default_model_catalog() if path is None else _catalog(path)
    # Check the judge's model before building the model client, so a model the
    # catalog cannot price stops start-up without opening a connection pool.
    try:
        catalog.require(parsed.model, ModelKind.CHAT)
    except UnknownModelError as exc:
        raise ConfigurationError(str(exc)) from exc
    models = Registry(MODEL_PORT, entry_points=entry_points)
    model_client: ModelClient = models.create(parsed.client.adapter, client_options)
    judge = LlmJudgeDecisionClient(
        model_client,
        model=parsed.model,
        timeout_seconds=parsed.timeout_seconds,
        max_tokens=parsed.max_tokens,
        catalog=catalog,
    )
    breaker = CircuitBreaker(
        failure_threshold=parsed.breaker_failures,
        reset_after=parsed.breaker_reset_seconds,
        is_failure=counts_as_decision_failure,
    )
    return decorate(judge, breaker, port=DECISIONS_PORT.name)


def _catalog(path: str) -> ModelCatalog:
    try:
        return load_model_catalog(Path(path))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot read the model catalog {path!r}: {exc}") from exc
