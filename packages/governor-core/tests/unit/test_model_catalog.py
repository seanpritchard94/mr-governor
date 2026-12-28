"""The model catalog: prices, capabilities and loading.

The pricing cases are ported from GOVERNOR's ``test_models.py`` (by way of
``governor_llm_anthropic``'s catalog test, which this replaces), and the
expected rates are Anthropic's published prices as of the catalog's date.
"""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from governor_core.model_catalog import (
    ModelCatalog,
    ModelKind,
    Thinking,
    UnknownModelError,
    default_model_catalog,
    load_model_catalog,
    parse_model_catalog,
)
from governor_core.types.cost import Usage

CATALOG = default_model_catalog()


def test_the_default_catalog_lists_current_haiku_sonnet_and_opus() -> None:
    chat = [m.id for m in CATALOG.models if m.kind is ModelKind.CHAT]
    assert chat == [
        "claude-haiku-5-5",
        "claude-haiku-4-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
        "claude-sonnet-4-6",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "anthropic/claude-haiku-5.5",
    ]
    assert {m.provider for m in CATALOG.models} == {"anthropic", "openrouter", "typesafe"}


def test_haiku_5_5_costs_the_same_through_openrouter() -> None:
    # Plan 3.1: the second provider's entry, read from OpenRouter's model list.
    direct, routed = (
        CATALOG.require("claude-haiku-5-5"),
        CATALOG.require("anthropic/claude-haiku-5.5"),
    )
    assert routed.provider == "openrouter"
    assert routed.price == direct.price
    assert routed.capabilities.thinking_type() == "disabled"
    assert not routed.capabilities.prompt_caching  # the OpenAI Chat protocol sends no markers


def test_the_default_catalog_prices_the_jev_decision_model() -> None:
    # Record 0004: TypeSafe's standard rate, $0.042 per million input tokens, output free.
    jev = CATALOG.require("jev-1.16.0", ModelKind.DECISIONS)
    assert jev.provider == "typesafe"
    assert jev.source == "https://docs.typesafe.ai/models"
    assert jev.cost_usd(Usage(input_tokens=2_100, output_tokens=42)) == Decimal("0.0000882")
    assert jev.capabilities.thinking_type() is None
    assert not jev.capabilities.prompt_caching
    with pytest.raises(UnknownModelError, match="chat model 'jev-1.16.0'"):
        CATALOG.require("jev-1.16.0", ModelKind.CHAT)


def test_an_unknown_model_is_rejected_not_guessed() -> None:
    assert CATALOG.get("claude-imaginary") is None
    with pytest.raises(UnknownModelError, match="claude-imaginary.*claude-haiku-5-5"):
        CATALOG.require("claude-imaginary")


@pytest.mark.parametrize(
    ("model", "input_rate", "cache_write", "cache_read", "output_rate"),
    [
        ("claude-haiku-5-5", "0.10", "0.125", "0.01", "0.50"),
        ("claude-haiku-4-5", "1", "1.25", "0.10", "5"),
        ("claude-sonnet-5-6", "2", "2.50", "0.10", "10"),
        ("claude-sonnet-5-5", "2", "2.50", "0.10", "10"),
        ("claude-sonnet-4-6", "3", "3.75", "0.30", "15"),
        ("claude-opus-5-6", "4", "5", "0.20", "20"),
        ("claude-opus-5-5", "4", "5", "0.20", "20"),
    ],
)
def test_base_rates(
    model: str, input_rate: str, cache_write: str, cache_read: str, output_rate: str
) -> None:
    # Each input bucket at 100k tokens, Haiku 5.5's long-context threshold, so the
    # base rates apply; output tokens alone make no prompt.
    entry = CATALOG.require(model)
    assert entry.cost_usd(Usage(input_tokens=100_000)) == Decimal(input_rate) / 10
    assert entry.cost_usd(Usage(cache_write_tokens=100_000)) == Decimal(cache_write) / 10
    assert entry.cost_usd(Usage(cache_read_tokens=100_000)) == Decimal(cache_read) / 10
    assert entry.cost_usd(Usage(output_tokens=1_000_000)) == Decimal(output_rate)


def test_haiku_5_5_long_context_rates_apply_to_the_whole_request() -> None:
    entry = CATALOG.require("claude-haiku-5-5")
    short = entry.cost_usd(Usage(input_tokens=100_000, output_tokens=1_000))
    assert short == Decimal("0.0105")
    # 110k prompt tokens, counting the cache reads: the long rates apply to every bucket.
    long = entry.cost_usd(Usage(input_tokens=60_000, cache_read_tokens=50_000, output_tokens=1_000))
    assert (
        long
        == (60_000 * Decimal("0.50") + 50_000 * Decimal("0.05") + 1_000 * Decimal("2.50"))
        / 1_000_000
    )


@pytest.mark.parametrize(
    ("model", "thinking"),
    [
        ("claude-haiku-5-5", "disabled"),
        ("claude-haiku-4-5", None),
        ("claude-sonnet-5-6", None),
        ("claude-sonnet-5-5", "between_tools"),
        ("claude-sonnet-4-6", None),
        ("claude-opus-5-6", None),
        ("claude-opus-5-5", None),
        ("anthropic/claude-haiku-5.5", "disabled"),
    ],
)
def test_thinking_setting_per_model(model: str, thinking: str | None) -> None:
    assert CATALOG.require(model).capabilities.thinking_type() == thinking


def test_the_always_thinking_models_are_marked() -> None:
    always = [m.id for m in CATALOG.models if m.capabilities.thinking is Thinking.ALWAYS_ON]
    assert always == ["claude-sonnet-5-6", "claude-opus-5-6", "claude-opus-5-5"]


def test_every_default_anthropic_model_takes_cache_markers() -> None:
    anthropic = [m for m in CATALOG.models if m.provider == "anthropic"]
    assert anthropic and all(m.capabilities.prompt_caching for m in anthropic)


_MINIMAL = """
as_of: "2026-01-01"
source: test
models:
  - id: m1
    provider: local
    price: {input: "1", output: "2"}
"""


def test_a_catalog_file_parses_with_conservative_defaults(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(_MINIMAL, encoding="utf-8")
    catalog = load_model_catalog(path)
    entry = catalog.require("m1")
    assert entry.price.cache_read == 0
    assert not entry.capabilities.prompt_caching
    assert entry.capabilities.thinking_type() is None
    assert entry.cost_usd(Usage(input_tokens=1_000_000, output_tokens=1_000_000)) == 3


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (
            _MINIMAL + "  - id: m1\n    provider: local\n    price: {input: '1', output: '1'}\n",
            "repeat",
        ),
        (_MINIMAL.replace('input: "1"', 'input: "-1"'), "greater than or equal"),
        (_MINIMAL.replace('input: "1"', 'input: "nan"'), "finite"),
        (
            _MINIMAL.replace("provider: local", "provider: local\n    provider: other"),
            "duplicate key",
        ),
        (_MINIMAL.replace("source: test", "source: test\ncolour: red"), "Extra inputs"),
        (_MINIMAL.replace("provider: local", "provider: Local!"), "pattern"),
    ],
)
def test_a_bad_catalog_is_refused(text: str, match: str) -> None:
    with pytest.raises((ValidationError, ValueError), match=match):
        parse_model_catalog(text)


def test_the_catalog_is_immutable() -> None:
    with pytest.raises(ValidationError):
        CATALOG.as_of = "never"  # type: ignore[misc]  # frozen: the assignment must fail
    assert isinstance(CATALOG, ModelCatalog)
