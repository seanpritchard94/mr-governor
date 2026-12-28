"""Entry point ``governor.model`` = ``anthropic``: builds the client from its options."""

from __future__ import annotations

from pathlib import Path

import httpx2
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat

from governor_core.errors import ConfigurationError
from governor_core.model_catalog import ModelCatalog, load_model_catalog
from governor_core.registry import AdapterOptions, parse_options
from governor_llm_anthropic.client import AnthropicMessagesClient

__all__ = ["AnthropicOptions", "load"]


class AnthropicOptions(BaseModel):
    """``base_url`` is the gateway's LLM listener. No provider key: the gateway holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: HttpUrl
    timeout_seconds: PositiveFloat = 300.0
    """The request timeout. The visit's deadline bounds a call too (the runtime)."""
    ca_bundle: str | None = Field(default=None, min_length=1)
    """A CA bundle path, such as the compose stack's development CA; else the system store."""
    model_catalog: str | None = Field(default=None, min_length=1)
    """A model catalog file in place of the core's default: the one the engine reads."""


def load(options: AdapterOptions) -> AnthropicMessagesClient:
    parsed = parse_options(AnthropicOptions, options)
    catalog = None if parsed.model_catalog is None else _catalog(parsed.model_catalog)
    http = httpx2.AsyncClient(
        timeout=httpx2.Timeout(parsed.timeout_seconds),
        verify=parsed.ca_bundle if parsed.ca_bundle is not None else True,
    )
    return AnthropicMessagesClient(str(parsed.base_url), http, catalog=catalog)


def _catalog(path: str) -> ModelCatalog:
    try:
        return load_model_catalog(Path(path))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot read the model catalog {path!r}: {exc}") from exc
