"""The gateway's cost catalog, compiled from the core's model catalog (plan 3.3)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from governor_core.model_catalog import (
    LongContextRates,
    ModelCatalog,
    ModelEntry,
    ModelPrice,
    default_model_catalog,
)
from governor_gateway_agentgateway import (
    COST_CATALOG_FILE,
    GATEWAY_PROVIDERS,
    PolicyCompileError,
    compile_cost_catalog,
)

ROOT = Path(__file__).parents[4]


def _compiled(catalog: ModelCatalog) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(compile_cost_catalog(catalog))
    return data


def test_every_default_model_is_priced_under_its_gateway_provider() -> None:
    catalog = default_model_catalog()
    providers = _compiled(catalog)["providers"]
    for entry in catalog.models:
        models = providers[GATEWAY_PROVIDERS[entry.provider]]["models"]
        assert entry.id in models, entry.id
    # OpenRouter is reached through agentgateway's openai provider (plan 3.1).
    assert "anthropic/claude-haiku-5.5" in providers["openai"]["models"]
    assert "jev-1.16.0" in providers["typesafe"]["models"]


def test_long_context_rates_become_a_context_tier_that_reprices_the_whole_request() -> None:
    haiku = _compiled(default_model_catalog())["providers"]["anthropic"]["models"][
        "claude-haiku-5-5"
    ]
    assert haiku["rates"] == {
        "input": "0.1",
        "output": "0.5",
        "cacheRead": "0.01",
        "cacheWrite": "0.125",
        "reasoning": "0.5",
    }
    assert haiku["tiers"] == [
        {
            "contextOver": 100000,
            "rates": {
                "input": "0.5",
                "output": "2.5",
                "cacheRead": "0.05",
                "cacheWrite": "0.625",
                "reasoning": "2.5",
            },
        }
    ]


def test_a_model_without_long_context_rates_gets_its_base_rates_as_its_only_tier() -> None:
    """So no context tier of the gateway's built-in catalog survives the overlay."""
    sonnet = _compiled(default_model_catalog())["providers"]["anthropic"]["models"][
        "claude-sonnet-4-6"
    ]
    assert sonnet["tiers"] == [{"contextOver": 0, "rates": sonnet["rates"]}]
    jev = _compiled(default_model_catalog())["providers"]["typesafe"]["models"]["jev-1.16.0"]
    assert jev["rates"] == {
        "input": "0.042",
        "output": "0",
        "cacheRead": "0",
        "cacheWrite": "0",
        "reasoning": "0",
    }


def test_a_provider_the_gateway_cannot_map_fails_compilation() -> None:
    catalog = ModelCatalog(
        as_of="t",
        source="t",
        models=(
            ModelEntry(
                id="m", provider="elsewhere", price=ModelPrice(input=Decimal(1), output=Decimal(1))
            ),
        ),
    )
    with pytest.raises(PolicyCompileError, match="elsewhere"):
        compile_cost_catalog(catalog)


def test_the_output_is_deterministic_and_the_checked_in_file_is_current() -> None:
    text = compile_cost_catalog(default_model_catalog())
    assert text == compile_cost_catalog(default_model_catalog())
    checked_in = ROOT / "infra" / "agentgateway" / "policy" / COST_CATALOG_FILE
    assert checked_in.read_text("utf-8") == text, "stale: run `make policy`"


def test_long_context_threshold_and_rates_round_trip() -> None:
    price = ModelPrice(
        input=Decimal("1"),
        output=Decimal("2"),
        long_context=LongContextRates(
            above_prompt_tokens=200_000, input=Decimal("2"), output=Decimal("4")
        ),
    )
    catalog = ModelCatalog(
        as_of="t", source="t", models=(ModelEntry(id="m", provider="anthropic", price=price),)
    )
    model = _compiled(catalog)["providers"]["anthropic"]["models"]["m"]
    assert model["tiers"][0]["contextOver"] == 200_000
    assert model["tiers"][0]["rates"]["input"] == "2"
