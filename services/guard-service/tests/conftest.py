"""Fakes for guard-service's tests: a word guard and a service wired through the real root."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

import pytest

from governor_core.composition import Resolver
from governor_core.config import AdapterSelection
from governor_core.guard_chain import GuardMode
from governor_core.ports.guard import Allow, Block, Guard, GuardInput, GuardPoint, Redact, Verdict
from governor_core.registry import AdapterOptions
from governor_guard_service.settings import GuardLinkSettings, GuardServiceSettings
from governor_guard_service.wiring import GuardServiceRuntime, Registries, wire

BLOCK_WORD = "INJECT"
SECRET = "sk-test-0000"
MASK = "[SECRET]"


class WordGuard:
    """Blocks text holding ``INJECT`` and redacts a fake key. Records what it saw."""

    BLOCK = BLOCK_WORD
    SECRET = SECRET
    MASK = MASK

    def __init__(self) -> None:
        self.seen: list[GuardInput] = []

    async def check(self, input: GuardInput) -> Verdict:
        self.seen.append(input)
        if BLOCK_WORD in input.content:
            return Block(reason="injection")
        if SECRET in input.content:
            return Redact(content=input.content.replace(SECRET, MASK))
        return Allow()


type ServiceFactory = Callable[..., GuardServiceRuntime]


@pytest.fixture
def guard() -> WordGuard:
    return WordGuard()


@pytest.fixture(scope="session")
def make_service() -> ServiceFactory:
    """``make_service(guard, points=..., mode=..., clock=..., **settings)``: the wired service."""
    return service


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def link(mode: GuardMode = GuardMode.ENFORCE, name: str = "words") -> GuardLinkSettings:
    return GuardLinkSettings(name=name, guard=AdapterSelection(adapter="words"), mode=mode)


ALL_POINTS = (
    GuardPoint.INBOUND_CONTEXT,
    GuardPoint.LLM_REQUEST,
    GuardPoint.LLM_RESPONSE,
    GuardPoint.TOOL_AUTHORIZATION,
)


def service(
    guard: Guard,
    *,
    points: tuple[GuardPoint, ...] = ALL_POINTS,
    mode: GuardMode = GuardMode.ENFORCE,
    clock: Callable[[], float] | None = None,
    **settings: Any,
) -> GuardServiceRuntime:
    registries = Registries()

    def load(options: AdapterOptions) -> Guard:
        return guard

    registries.guard.register("words", load)
    chains: dict[GuardPoint, tuple[GuardLinkSettings, ...]] = {p: (link(mode),) for p in points}
    extra: dict[str, Any] = {"clock": clock} if clock is not None else {}
    return wire(GuardServiceSettings(chains=chains, **settings), Resolver(), registries, **extra)
