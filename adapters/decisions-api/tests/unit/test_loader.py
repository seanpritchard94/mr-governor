"""The adapter's options and the circuit breaker the loader wraps the client in."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from governor_core.decorators import CircuitOpenError
from governor_core.errors import ConfigurationError
from governor_core.ports.decisions import (
    DECISIONS_PORT,
    DecisionClient,
    DecisionInput,
    DecisionUnavailableError,
    Question,
    QuestionKind,
)
from governor_core.registry import AdapterOptionsError, Registry
from governor_decisions_api.loader import load

QUESTION = Question(name="q", version=1, kind=QuestionKind.PREDICATE, instructions="Yes?")
# Nothing listens on port 1, so every call fails fast with a refused connection.
DEAD = "https://127.0.0.1:1"


def test_the_loader_needs_a_gateway_url_and_binds_jev_by_default() -> None:
    with pytest.raises(AdapterOptionsError):
        load({})
    with pytest.raises(AdapterOptionsError):
        load({"base_url": DEAD, "api_key": "never"})  # no key option: the gateway holds it
    client = load({"base_url": DEAD})
    assert isinstance(client, DecisionClient)
    assert client.model == "jev-1.16.0"  # type: ignore[attr-defined]  # the adapter's own property


def test_an_unknown_or_chat_model_stops_start_up() -> None:
    with pytest.raises(ConfigurationError, match="not in the model catalog"):
        load({"base_url": DEAD, "model": "jev-latest"})
    with pytest.raises(ConfigurationError, match="decisions model"):
        load({"base_url": DEAD, "model": "claude-haiku-4-5"})


def test_the_loader_reads_a_deployment_catalog(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        'as_of: "2026-01-01"\nsource: test\nmodels:\n'
        '  - {id: dm-2, provider: other, kind: decisions, price: {input: "1", output: "0"}}\n',
        encoding="utf-8",
    )
    client = load({"base_url": DEAD, "model": "dm-2", "model_catalog": str(path)})
    assert client.model == "dm-2"  # type: ignore[attr-defined]  # the adapter's own property
    with pytest.raises(ConfigurationError, match="cannot read the model catalog"):
        load({"base_url": DEAD, "model_catalog": str(tmp_path / "none")})


def test_the_entry_point_is_reachable_through_the_registry() -> None:
    resolution = Registry(DECISIONS_PORT).resolve("decisions-api", {"base_url": DEAD})
    assert isinstance(resolution.instance, DecisionClient)
    assert not resolution.degraded


def test_the_breaker_opens_after_consecutive_failures() -> None:
    client = load({"base_url": DEAD, "breaker_failures": 2, "breaker_reset_seconds": 60})

    async def three_calls() -> list[type[BaseException]]:
        raised: list[type[BaseException]] = []
        for _ in range(3):
            try:
                await client.decide(DecisionInput(text="x"), (QUESTION,))
            except Exception as exc:
                raised.append(type(exc))
        return raised

    assert asyncio.run(three_calls()) == [
        DecisionUnavailableError,
        DecisionUnavailableError,
        CircuitOpenError,
    ]
