"""Entry point ``governor.model`` = ``anthropic``: builds the client from its options."""

from __future__ import annotations

import httpx2
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat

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


def load(options: AdapterOptions) -> AnthropicMessagesClient:
    parsed = parse_options(AnthropicOptions, options)
    http = httpx2.AsyncClient(
        timeout=httpx2.Timeout(parsed.timeout_seconds),
        verify=parsed.ca_bundle if parsed.ca_bundle is not None else True,
    )
    return AnthropicMessagesClient(str(parsed.base_url), http)
