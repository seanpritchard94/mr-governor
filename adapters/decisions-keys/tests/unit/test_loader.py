"""The loader builds the wrapped decision adapter by name and passes the source's model on."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pytest

from governor_core.errors import ConfigurationError, UnknownAdapterError
from governor_core.ports.decisions import DecisionClient
from governor_core.registry import AdapterOptions, AdapterOptionsError, EntryPointLike
from governor_core.types.json import JsonValue
from governor_decisions_keys.client import SafeKeyDecisionClient
from governor_decisions_keys.loader import build, load

CATALOG = str(Path(__file__).resolve().parents[4] / "infra" / "decisions" / "model-catalog.yaml")
BASE: dict[str, JsonValue] = {"base_url": "https://gateway.invalid:4443"}
API: dict[str, JsonValue] = {"adapter": "decisions-api", "options": BASE}


def _api(**options: JsonValue) -> dict[str, JsonValue]:
    return {"adapter": "decisions-api", "options": {**BASE, **options}}


@dataclass(frozen=True)
class _EntryPoint:
    name: str
    loaded: object
    value: str = "tests:loader"

    def load(self) -> object:
        return self.loaded


def test_it_wraps_the_real_decisions_api_adapter_and_binds_the_model() -> None:
    options = {**API["options"], "model_catalog": CATALOG}  # type: ignore[dict-item]  # a literal
    client = load(
        {"client": {"adapter": "decisions-api", "options": options}, "model": "gemini-decision-2"}
    )
    assert isinstance(client, SafeKeyDecisionClient)
    assert isinstance(client, DecisionClient)


def test_the_model_is_checked_by_the_wrapped_adapter() -> None:
    # The core's default catalog does not price gemini-decision-2: start-up stops.
    with pytest.raises(ConfigurationError, match="gemini-decision-2"):
        load({"client": API, "model": "gemini-decision-2"})


def test_a_different_model_in_the_wrapped_options_stops_start_up() -> None:
    options = {**API["options"], "model": "jev-1.16.0"}  # type: ignore[dict-item]  # a literal
    with pytest.raises(ConfigurationError, match="names model 'gemini-decision-2'"):
        load(
            {
                "client": {"adapter": "decisions-api", "options": options},
                "model": "gemini-decision-2",
            }
        )


def test_the_options_are_strict_and_it_cannot_wrap_itself() -> None:
    with pytest.raises(AdapterOptionsError):
        load({})
    with pytest.raises(AdapterOptionsError):
        load({"client": API, "api_key": "never"})
    with pytest.raises(ConfigurationError, match="cannot wrap itself"):
        load({"client": {"adapter": "decisions-keys", "options": {"client": API}}})
    with pytest.raises(UnknownAdapterError):
        load({"client": {"adapter": "no-such-decisions-adapter"}})


def test_the_model_reaches_the_wrapped_adapters_options() -> None:
    seen: list[AdapterOptions] = []

    def inner(options: AdapterOptions) -> object:
        seen.append(options)
        return SafeKeyDecisionClient.__new__(SafeKeyDecisionClient)

    def entry_points(group: str) -> Iterable[EntryPointLike]:
        assert group == "governor.decisions"
        return [_EntryPoint("fake", inner)]

    build(
        {"client": {"adapter": "fake", "options": {"x": 1}}, "model": "m"},
        entry_points=entry_points,
    )
    build({"client": {"adapter": "fake", "options": {"x": 1}}}, entry_points=entry_points)
    assert seen == [{"x": 1, "model": "m"}, {"x": 1}]
