"""The memory publisher: delivery through the fake gateway's shared endpoint, retries and expiry."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import HttpUrl, SecretStr

from governor_core.engine.outbox import (
    Delivery,
    InMemoryOutbox,
    MemoryPublisher,
    OutboxItem,
    OutboxState,
    retry_delay,
)
from governor_core.engine.tokens import MEMORY_TOKEN_TTL, VisitTokens
from governor_core.memory import MEMORY_CATALOG, MEMORY_TARGET
from governor_core.policy import PolicyModel, Role, RoleKind
from governor_core.ports.tools import ToolSession, ToolSessionError
from governor_testkit.contracts.outbox import outbox_item
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.engine import GatewaySessions
from governor_testkit.gateway import FakeGateway
from governor_testkit.memory_service import FakeMemoryService
from governor_testkit.stores import FakeCallLog

T0 = datetime(2026, 12, 28, 12, tzinfo=UTC)
SHARED = HttpUrl("http://gateway.invalid/mcp")


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


def policy() -> PolicyModel:
    tools = frozenset(t.name for t in MEMORY_CATALOG.tools)
    engine = Role(name="contract.engine", kind=RoleKind.ENGINE, tools=tools)
    return PolicyModel(roles={engine.name: engine}, catalog=tools)


class World:
    def __init__(self) -> None:
        self.clock = Clock()
        self.issuer = FakeCredentialIssuer(clock=self.clock)
        self.gateway = FakeGateway(policy(), issuer=self.issuer)
        self.memory = FakeMemoryService()
        self.gateway.mount(MEMORY_TARGET, self.memory.server())
        self.outbox = InMemoryOutbox()
        self.tokens = VisitTokens(self.issuer, FakeCallLog(), clock=self.clock)
        self.publisher = MemoryPublisher(
            self.outbox,
            self.tokens,
            GatewaySessions(self.gateway),
            SHARED,
            clock=self.clock,
            jitter=lambda: 1.0,
        )

    def add(self, *items: OutboxItem) -> None:
        asyncio.run(self.outbox.add(items))

    def deliver(self) -> dict[Delivery, int]:
        return asyncio.run(self.publisher.deliver_due())


def test_retry_delays_grow_to_the_cap_with_jitter_above_the_base() -> None:
    assert [retry_delay(n).total_seconds() for n in range(0, 10)] == [
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        300,
        300,
    ]
    assert retry_delay(5, jitter=0.0) == timedelta(seconds=2)
    assert retry_delay(5, jitter=0.5) == timedelta(seconds=32)
    assert retry_delay(10_000) == timedelta(minutes=5)


def test_delivery_is_on_the_shared_endpoint_under_a_scoped_engine_token() -> None:
    world = World()
    world.add(outbox_item(0), outbox_item(1, run_id="run-2"))
    assert world.deliver()[Delivery.DELIVERED] == 2
    assert sorted(world.memory.stored) == ["run-1/Collect/0", "run-2/Collect/1"]
    minted = {c.run_id: c for c in world.issuer.issued}
    for run_id in ("run-1", "run-2"):
        claims = minted[run_id]
        assert (claims.sub, claims.role, claims.mem_scope) == (
            f"{run_id}/engine",
            "contract.engine",
            "contract:key.a",
        )
        assert claims.expires_at == T0 + MEMORY_TOKEN_TTL


def test_an_item_older_than_max_age_is_rejected() -> None:
    world = World()
    world.memory.unavailable = 100
    world.add(outbox_item(0))
    assert world.deliver()[Delivery.RETRY] == 1
    world.clock.now = T0 + timedelta(days=8)
    assert world.deliver()[Delivery.REJECTED] == 1
    entry = asyncio.run(world.outbox.entry("run-1/Collect/0"))
    assert entry is not None and entry.state is OutboxState.REJECTED
    assert entry.last_error is not None and entry.last_error.startswith("expired:")


class _DownSessions:
    def open(self, endpoint: HttpUrl, token: SecretStr) -> _Down:
        return _Down()


class _Down:
    async def __aenter__(self) -> ToolSession:
        raise ToolSessionError("connection refused")

    async def __aexit__(self, *args: object) -> None:
        return None


def test_a_gateway_that_cannot_be_reached_leaves_every_item_waiting() -> None:
    world = World()
    world.publisher = MemoryPublisher(
        world.outbox, world.tokens, _DownSessions(), SHARED, clock=world.clock, jitter=lambda: 0.0
    )
    world.add(outbox_item(0), outbox_item(1))
    assert world.deliver() == {Delivery.DELIVERED: 0, Delivery.RETRY: 2, Delivery.REJECTED: 0}
    entry = asyncio.run(world.outbox.entry("run-1/Collect/1"))
    assert entry is not None
    assert entry.attempts == 1 and entry.next_attempt_at == T0 + timedelta(seconds=2)
    assert entry.last_error == "ToolSessionError: connection refused"


def test_run_delivers_when_kicked_and_stops_when_cancelled() -> None:
    world = World()
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        await asyncio.Event().wait()  # only a kick wakes the loop

    world.publisher = MemoryPublisher(
        world.outbox,
        world.tokens,
        GatewaySessions(world.gateway),
        SHARED,
        clock=world.clock,
        sleep=sleep,
    )

    async def go() -> None:
        task = asyncio.create_task(world.publisher.run())
        await asyncio.sleep(0.05)
        await world.outbox.add([outbox_item(0)])
        world.publisher.kick()
        for _ in range(100):
            if world.memory.stored:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert list(world.memory.stored) == ["run-1/Collect/0"]
    assert slept and slept[0] == 30.0, "idle wait with nothing due"
