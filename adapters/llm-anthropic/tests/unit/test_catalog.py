"""The pricing table, ported from GOVERNOR's ``test_models.py``."""

from decimal import Decimal

import pytest

from governor_core.types.cost import Usage
from governor_llm_anthropic.catalog import UnknownModelError, get_model_spec, supported_models
from governor_llm_anthropic.loader import load


def test_selectable_models() -> None:
    assert supported_models() == [
        "claude-haiku-4-5",
        "claude-haiku-5-5",
        "claude-sonnet-4-6",
        "claude-sonnet-5-5",
    ]


def test_unknown_model_is_rejected_not_guessed() -> None:
    with pytest.raises(UnknownModelError, match="Supported models"):
        get_model_spec("claude-imaginary")


@pytest.mark.parametrize(
    ("model", "input_rate", "output_rate"),
    [
        ("claude-haiku-4-5", "1.0", "5.0"),
        ("claude-haiku-5-5", "0.10", "0.50"),
        ("claude-sonnet-4-6", "3.0", "15.0"),
        ("claude-sonnet-5-5", "2.0", "10.0"),
    ],
)
def test_base_rates(model: str, input_rate: str, output_rate: str) -> None:
    # 100k tokens: at or under haiku-5-5's long-prompt threshold, so base rates apply.
    spec = get_model_spec(model)
    assert spec.cost_usd(Usage(input_tokens=100_000)) == Decimal(input_rate) / 10
    assert spec.cost_usd(Usage(output_tokens=100_000)) == Decimal(output_rate) / 10


def test_sonnet_5_5_cache_read_is_ten_cents_per_million() -> None:
    assert get_model_spec("claude-sonnet-5-5").cost_usd(
        Usage(cache_read_tokens=1_000_000)
    ) == Decimal("0.1")


def test_haiku_5_5_long_prompt_tier_applies_to_whole_request() -> None:
    spec = get_model_spec("claude-haiku-5-5")
    short = spec.cost_usd(Usage(input_tokens=100_000, output_tokens=1_000))
    long = spec.cost_usd(Usage(input_tokens=60_000, cache_read_tokens=50_000, output_tokens=1_000))
    assert short == Decimal("0.0105")
    # 110k prompt tokens: the long rates apply to every bucket.
    assert (
        long
        == (
            60_000 * Decimal("0.50")
            + 50_000 * Decimal("0.50") * Decimal("0.10")
            + 1_000 * Decimal("2.50")
        )
        / 1_000_000
    )


@pytest.mark.parametrize(
    ("model", "thinking"),
    [
        ("claude-haiku-4-5", None),
        ("claude-haiku-5-5", {"type": "disabled"}),
        ("claude-sonnet-4-6", None),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
    ],
)
def test_thinking_setting_per_model(model: str, thinking: dict[str, str] | None) -> None:
    settings = get_model_spec(model).request_settings()
    assert settings.get("thinking") == thinking


def test_request_settings_do_not_leak_shared_state() -> None:
    spec = get_model_spec("claude-haiku-5-5")
    first = spec.request_settings()
    thinking = first["thinking"]
    assert isinstance(thinking, dict)
    thinking["type"] = "enabled"
    assert spec.request_settings() == {"thinking": {"type": "disabled"}}


def test_loader_needs_a_gateway_url() -> None:
    from governor_core.registry import AdapterOptionsError

    with pytest.raises(AdapterOptionsError):
        load({})
    client = load({"base_url": "https://agentgateway:8443"})
    assert client is not None
