"""The model catalog: every model a run may call, with its price and capabilities.

Architecture 7.4 and plan 3.2. GOVERNOR's ``models.py`` table grows into this
catalog, and it is the only price list:

- the engine's preflight rejects a run whose lifecycle tiers bind a model the
  catalog cannot price (:func:`~governor_core.engine.pricing.bind_models`);
- a ``ModelClient`` adapter meters each call's cost inline from it, and sends
  cache markers and thinking settings only to models whose capabilities say
  they accept them;
- from 3.3 the policy compiler writes the gateway's cost configuration from it,
  so the gateway's metered cost and the engine's preflight price agree.

The catalog is data. The core ships a default (``default.yaml``, prices read
from the provider's published price list on the date it records), and a
deployment may point the engine and the worker's model adapter at its own
file instead. A model id appears once, whatever its provider.
"""

from __future__ import annotations

import functools
import hashlib
from collections import Counter
from decimal import Decimal
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import Field, PositiveInt, StringConstraints, model_validator

from governor_core.lifecycle.loader import StrictYamlLoader
from governor_core.types.base import FrozenModel
from governor_core.types.cost import Usage

__all__ = [
    "LongContextRates",
    "ModelCapabilities",
    "ModelCatalog",
    "ModelEntry",
    "ModelKind",
    "ModelPrice",
    "Thinking",
    "TokenRates",
    "UnknownModelError",
    "default_model_catalog",
    "load_model_catalog",
    "parse_model_catalog",
]

_PER_M = Decimal(1_000_000)

type Rate = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
"""USD per million tokens."""

type ProviderName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]*$")]


class UnknownModelError(LookupError):
    """The catalog has no entry for this model, so no call may be made with it."""

    def __init__(self, model_id: str, known: list[str], kind: ModelKind | None = None) -> None:
        self.model_id = model_id
        what = "model" if kind is None else f"{kind.value} model"
        super().__init__(
            f"{what} {model_id!r} is not in the model catalog; it lists {', '.join(known)}"
        )

    def __str__(self) -> str:
        return str(self.args[0])


class ModelKind(StrEnum):
    """What a model answers. A phase's tier may bind only a chat model."""

    CHAT = "chat"
    """Completions over the canonical message format (the ``ModelClient`` port)."""
    DECISIONS = "decisions"
    """Typed questions answered with probabilities (the ``DecisionClient`` port)."""


class Thinking(StrEnum):
    """How a model thinks, and so what ``thinking`` field a request sends it.

    mr-governor's runtimes replay only text and tool calls, so a client turns
    thinking off wherever the model allows it.
    """

    OFF_BY_DEFAULT = "off_by_default"
    """The model thinks only when asked: send no ``thinking`` field."""
    DISABLED = "disabled"
    """Send ``{"type": "disabled"}``."""
    BETWEEN_TOOLS = "between_tools"
    """The model rejects ``disabled``; ``between_tools`` is its lowest setting."""
    ALWAYS_ON = "always_on"
    """The model always thinks and accepts no off setting: send no field."""


class ModelCapabilities(FrozenModel):
    """What a request may ask of the model."""

    prompt_caching: bool = False
    """Accepts cache markers. A client sends none to a model without it."""
    thinking: Thinking = Thinking.OFF_BY_DEFAULT
    parallel_tool_calls: bool = False
    """May return several tool calls in one turn."""

    def thinking_type(self) -> str | None:
        """The ``thinking.type`` a request sends, or ``None`` to leave the field out."""
        if self.thinking in (Thinking.DISABLED, Thinking.BETWEEN_TOOLS):
            return self.thinking.value
        return None


class TokenRates(FrozenModel):
    """USD per million tokens for each of the four disjoint usage buckets."""

    input: Rate
    output: Rate
    cache_write: Rate = Decimal(0)
    """Writing to the prompt cache (the 5-minute cache, the only one clients ask for)."""
    cache_read: Rate = Decimal(0)

    def cost_usd(self, usage: Usage) -> Decimal:
        return (
            usage.input_tokens * self.input
            + usage.cache_write_tokens * self.cache_write
            + usage.cache_read_tokens * self.cache_read
            + usage.output_tokens * self.output
        ) / _PER_M


class LongContextRates(TokenRates):
    """Rates for a request whose prompt is longer than ``above_prompt_tokens``.

    The prompt counts every input token, cache reads and writes included, and
    the rates apply to the whole request, output too.
    """

    above_prompt_tokens: PositiveInt


class ModelPrice(TokenRates):
    """A model's price: base rates, and the long-context rates if it has them."""

    long_context: LongContextRates | None = None

    def rates_for(self, usage: Usage) -> TokenRates:
        long = self.long_context
        if long is not None and usage.total_input_tokens > long.above_prompt_tokens:
            return long
        return self

    def cost_usd(self, usage: Usage) -> Decimal:
        return TokenRates.cost_usd(self.rates_for(usage), usage)


class ModelEntry(FrozenModel):
    """One model: its id (as the provider and the gateway name it), price and capabilities."""

    id: str = Field(min_length=1)
    provider: ProviderName
    kind: ModelKind = ModelKind.CHAT
    price: ModelPrice
    capabilities: ModelCapabilities = ModelCapabilities()
    source: str | None = Field(default=None, min_length=1)
    """Where this entry's price was read, if not the catalog's ``source``."""

    def cost_usd(self, usage: Usage) -> Decimal:
        """Price one call's usage."""
        return self.price.cost_usd(usage)


class ModelCatalog(FrozenModel):
    """The models a deployment may call. Lookups fail loudly rather than guess a price."""

    as_of: str = Field(min_length=1)
    """When the prices were read from ``source``."""
    source: str = Field(min_length=1)
    """Where the prices were read, for entries that name no ``source`` of their own."""
    models: tuple[ModelEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        counts = Counter(m.id for m in self.models)
        repeated = sorted(i for i, n in counts.items() if n > 1)
        if repeated:
            raise ValueError(f"model ids repeat in the catalog: {repeated}")
        return self

    def ids(self) -> list[str]:
        return [m.id for m in self.models]

    def digest(self) -> str:
        """A SHA-256 of the catalog's content, the same for equal catalogs.

        The engine sends it with each visit, and the worker compares its own
        catalog's (plan 3.3): the two must price from the same list.
        """
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def get(self, model_id: str) -> ModelEntry | None:
        # A scan, not a cached index: ``model_copy`` would carry a stale one.
        return next((m for m in self.models if m.id == model_id), None)

    def require(self, model_id: str, kind: ModelKind | None = None) -> ModelEntry:
        """The entry, failing if it is missing or, when ``kind`` is given, of another kind."""
        entry = self.get(model_id)
        if entry is None or (kind is not None and entry.kind is not kind):
            known = self.ids() if kind is None else [m.id for m in self.models if m.kind is kind]
            raise UnknownModelError(model_id, known, kind)
        return entry


def parse_model_catalog(text: str) -> ModelCatalog:
    """Parse catalog YAML. Repeated keys are an error, as in a lifecycle file.

    Raises :class:`ValueError` for unreadable YAML and pydantic's
    ``ValidationError`` (also a ``ValueError``) for an invalid catalog.
    """
    try:
        raw = yaml.load(text, Loader=StrictYamlLoader)  # a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ValueError(f"the model catalog is not valid YAML: {exc}") from exc
    return ModelCatalog.model_validate(raw)


def load_model_catalog(path: Path) -> ModelCatalog:
    """Read a catalog file, such as a deployment's own in place of the default."""
    return parse_model_catalog(path.read_text(encoding="utf-8"))


@functools.cache
def default_model_catalog() -> ModelCatalog:
    """The catalog shipped with the core (``default.yaml``)."""
    text = files(__package__).joinpath("default.yaml").read_text(encoding="utf-8")
    return parse_model_catalog(text)
