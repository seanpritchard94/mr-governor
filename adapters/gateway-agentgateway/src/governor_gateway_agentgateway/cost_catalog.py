"""The gateway's cost configuration, compiled from the core's model catalog (plan 3.3).

agentgateway v1.8.1 prices each model call from a JSON catalog it loads with
``config.modelCatalog[].file`` and reloads when the file changes (spike S2,
decision record 0002). The core's :class:`~governor_core.model_catalog.ModelCatalog`
is the only price list (plan 3.2), so this module writes that file from it,
and the gateway's metered cost (the budget of record) and the engine's
preflight price agree. The policy suite checks that they do, call by call,
for every chat model (decision record 0024).

The schema, read from v1.8.1's ``crates/agentgateway/src/llm/catalog/model.rs``:
``providers.<provider>.models.<model>.rates`` holds USD per million tokens
(``input``, ``output``, ``cacheRead``, ``cacheWrite``, ``reasoning``), and
``tiers[]`` holds rates overlaid when a request's context (every prompt
token, cache reads and writes included) is over ``contextOver``. That is the
core's :class:`~governor_core.model_catalog.LongContextRates` exactly: the
whole request is repriced above the threshold, and a prompt of exactly the
threshold pays the base rates.

The file has no ``metadata``, so the gateway loads it as an overlay on its
built-in catalog, merged model by model. Every rate is written for every
model, so no built-in rate survives for a field the core prices. A model
with no long-context rates gets one tier at ``contextOver: 0`` with its base
rates, which replaces any context tier the built-in catalog has for it.
Service-tier rates (``priority``, ``flex``) the built-in catalog may hold
are left: they apply only when a provider reports that service tier, which
no mr-governor request asks for.

Prices are looked up by agentgateway's provider name, not the core's:
:data:`GATEWAY_PROVIDERS` maps one to the other, and a catalog provider it
does not name fails compilation rather than going unpriced.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from governor_core.model_catalog import ModelCatalog, ModelEntry, TokenRates
from governor_gateway_agentgateway.compiler import PolicyCompileError

__all__ = ["COST_CATALOG_FILE", "GATEWAY_PROVIDERS", "compile_cost_catalog"]

COST_CATALOG_FILE = "model-catalog.json"

GATEWAY_PROVIDERS: Mapping[str, str] = {
    "anthropic": "anthropic",
    "openrouter": "openai",
    "typesafe": "typesafe",
}
"""The core catalog's provider name to the agentgateway provider that serves it.

OpenRouter is reached through agentgateway's ``openai`` provider (plan 3.1),
so its models are priced under ``openai`` with OpenRouter's model ids.
"""


def compile_cost_catalog(catalog: ModelCatalog) -> str:
    """``catalog`` as agentgateway's cost catalog JSON: deterministic, sorted, one trailing newline."""
    providers: dict[str, dict[str, Any]] = {}
    for entry in catalog.models:
        provider = GATEWAY_PROVIDERS.get(entry.provider)
        if provider is None:
            raise PolicyCompileError(
                f"model {entry.id!r} names provider {entry.provider!r}, which the gateway's "
                f"cost catalog cannot map (known: {sorted(GATEWAY_PROVIDERS)})"
            )
        models = providers.setdefault(provider, {"models": {}})["models"]
        if entry.id in models:
            raise PolicyCompileError(f"model {entry.id!r} appears twice under {provider!r}")
        models[entry.id] = _model(entry)
    return json.dumps({"providers": providers}, indent=2, sort_keys=True) + "\n"


def _model(entry: ModelEntry) -> dict[str, Any]:
    price = entry.price
    long = price.long_context
    tier = (
        {"contextOver": long.above_prompt_tokens, "rates": _rates(long)}
        if long is not None
        else {"contextOver": 0, "rates": _rates(price)}
    )
    return {"rates": _rates(price), "tiers": [tier]}


def _rates(rates: TokenRates) -> dict[str, str]:
    # Reasoning tokens are output tokens to the core (``Usage`` has no bucket
    # for them); agentgateway takes them out of output and prices them apart.
    return {
        "input": _money(rates.input),
        "output": _money(rates.output),
        "cacheRead": _money(rates.cache_read),
        "cacheWrite": _money(rates.cache_write),
        "reasoning": _money(rates.output),
    }


def _money(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    return text if text != "-0" else "0"
