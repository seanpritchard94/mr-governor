"""The judge's options, the chat model adapter it builds by name, and its breaker."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pytest

from governor_core.decorators import CircuitOpenError
from governor_core.errors import AdapterStartError, ConfigurationError, UnknownAdapterError
from governor_core.ports.decisions import (
    DECISIONS_PORT,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Question,
    QuestionKind,
)
from governor_core.ports.model import ModelError, ModelRequest, ModelRequestRefused, ModelResponse
from governor_core.registry import (
    AdapterOptions,
    AdapterOptionsError,
    EntryPointLike,
    EntryPointSource,
    Registry,
)
from governor_core.types.json import JsonValue
from governor_decisions_llm_judge.loader import build, load

QUESTION = Question(name="q", version=1, kind=QuestionKind.PREDICATE, instructions="Yes?")
# Nothing listens on port 1, so a real model call fails fast with a refused connection.
GATEWAY: JsonValue = {"adapter": "anthropic", "options": {"base_url": "https://127.0.0.1:1"}}


class _Down:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise ModelError("HTTP 503")


class _Refusing:
    async def complete(self, request: ModelRequest) -> ModelResponse:
        raise ModelRequestRefused("HTTP 400")


@dataclass(frozen=True)
class _EntryPoint:
    name: str
    loaded: object
    value: str = "tests:loader"

    def load(self) -> object:
        return self.loaded


def _models(**clients: object) -> EntryPointSource:
    def entry_points(group: str) -> Iterable[EntryPointLike]:
        assert group == "governor.model"
        return [_EntryPoint(name, lambda options, c=c: c) for name, c in clients.items()]

    return entry_points


def _build(options: AdapterOptions, **clients: object) -> DecisionClient:
    return build(options, entry_points=_models(**clients))


def test_the_loader_needs_a_chat_model_adapter_and_binds_haiku_by_default() -> None:
    with pytest.raises(AdapterOptionsError):
        load({})
    with pytest.raises(AdapterOptionsError):
        load({"client": GATEWAY, "api_key": "never"})  # no key option: the gateway holds it
    with pytest.raises(AdapterOptionsError):
        # The model adapter's own options are checked too: it takes no key either.
        load({"client": {"adapter": "anthropic", "options": {"base_url": "x", "api_key": "k"}}})
    client = load({"client": GATEWAY})
    assert isinstance(client, DecisionClient)
    assert client.model == "claude-haiku-5-5"  # type: ignore[attr-defined]  # the adapter's own property


def test_an_unknown_unpriced_or_decision_model_stops_start_up() -> None:
    with pytest.raises(ConfigurationError, match="not in the model catalog"):
        load({"client": GATEWAY, "model": "claude-latest"})
    with pytest.raises(ConfigurationError, match="chat model"):
        load({"client": GATEWAY, "model": "jev-1.16.0"})
    with pytest.raises(UnknownAdapterError):
        load({"client": {"adapter": "no-such-model-adapter"}})


def test_a_model_adapter_that_fails_to_start_stops_the_judge() -> None:
    def broken(options: AdapterOptions) -> object:
        raise RuntimeError("cannot start")

    with pytest.raises(AdapterStartError):
        build(
            {"client": {"adapter": "broken"}},
            entry_points=lambda group: [_EntryPoint("broken", broken)],
        )


def test_the_loader_reads_a_deployment_catalog(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        'as_of: "2026-01-01"\nsource: test\nmodels:\n'
        '  - {id: judge-1, provider: other, price: {input: "1", output: "2"}}\n',
        encoding="utf-8",
    )
    client = _build(
        {"client": {"adapter": "down"}, "model": "judge-1", "model_catalog": str(path)},
        down=_Down(),
    )
    assert client.model == "judge-1"  # type: ignore[attr-defined]  # the adapter's own property
    with pytest.raises(ConfigurationError, match="cannot read the model catalog"):
        load({"client": GATEWAY, "model_catalog": str(tmp_path / "none")})


def test_the_deployment_catalog_reaches_the_model_client(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    path.write_text(
        'as_of: "2026-01-01"\nsource: test\nmodels:\n'
        '  - {id: judge-1, provider: anthropic, price: {input: "1", output: "2"}}\n',
        encoding="utf-8",
    )
    seen: list[AdapterOptions] = []

    def recording(options: AdapterOptions) -> object:
        seen.append(options)
        return _Down()

    def source(group: str) -> Iterable[EntryPointLike]:
        return [_EntryPoint("rec", recording)]

    build(
        {"client": {"adapter": "rec"}, "model": "judge-1", "model_catalog": str(path)},
        entry_points=source,
    )
    # A catalog only the client names is the judge's too.
    build(
        {"client": {"adapter": "rec", "options": {"model_catalog": str(path)}}, "model": "judge-1"},
        entry_points=source,
    )
    assert [o.get("model_catalog") for o in seen] == [str(path), str(path)]
    with pytest.raises(ConfigurationError, match="differs"):
        build(
            {
                "client": {
                    "adapter": "rec",
                    "options": {"model_catalog": str(tmp_path / "other.yaml")},
                },
                "model": "judge-1",
                "model_catalog": str(path),
            },
            entry_points=source,
        )
    # The real anthropic adapter takes the option, and prices the judge's model from it.
    client = load({"client": GATEWAY, "model": "judge-1", "model_catalog": str(path)})
    assert client.model == "judge-1"  # type: ignore[attr-defined]  # the adapter's own property


def test_the_entry_point_is_reachable_through_the_registry() -> None:
    resolution = Registry(DECISIONS_PORT).resolve("llm-judge", {"client": GATEWAY})
    assert isinstance(resolution.instance, DecisionClient)
    assert resolution.degraded is False


def test_the_breaker_opens_on_failures_and_ignores_request_errors() -> None:
    async def scenario() -> None:
        down = _build({"client": {"adapter": "down"}, "breaker_failures": 2}, down=_Down())
        for _ in range(2):
            with pytest.raises(DecisionUnavailableError):
                await down.decide(DecisionInput(text="t"), (QUESTION,))
        with pytest.raises(CircuitOpenError):
            await down.decide(DecisionInput(text="t"), (QUESTION,))

        refusing = _build(
            {"client": {"adapter": "refusing"}, "breaker_failures": 1}, refusing=_Refusing()
        )
        for _ in range(3):
            with pytest.raises(DecisionRequestError):
                await refusing.decide(DecisionInput(text="t"), (QUESTION,))

    asyncio.run(scenario())


def test_a_real_model_adapter_at_a_dead_gateway_is_unavailable() -> None:
    client = load({"client": GATEWAY, "timeout_seconds": 5})
    with pytest.raises(DecisionUnavailableError):
        asyncio.run(client.decide(DecisionInput(text="t"), (QUESTION,)))
