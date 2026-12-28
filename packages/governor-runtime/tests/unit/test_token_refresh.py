"""The worker renews its phase token through the engine as it ages (plan 2.1)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx2
from pydantic import SecretStr

from governor_runtime.token_refresh import RETRY_AFTER, RefreshingBearer

T0 = datetime(2026, 12, 27, 12, tzinfo=UTC)
REFRESH_URL = "https://engine.mrg.local/tokens/refresh"


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


class Engine:
    """The refresh endpoint: renews ``tok-N`` as ``tok-N+1`` until told to refuse."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.presented: list[str] = []
        self.answer: int = 200
        self.fail_network = False

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if self.fail_network:
            raise httpx2.ConnectError("engine unreachable", request=request)
        presented = request.headers["authorization"].removeprefix("Bearer ")
        self.presented.append(presented)
        if self.answer != 200:
            return httpx2.Response(self.answer, json={"error": "no", "reason": "visit_closed"})
        number = int(presented.removeprefix("tok-")) + 1
        expires = self.clock.now + timedelta(minutes=5)
        return httpx2.Response(
            200, text=json.dumps({"token": f"tok-{number}", "expires_at": expires.isoformat()})
        )


class Gateway:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.seen.append(request.headers["authorization"])
        return httpx2.Response(200, json={})


def world() -> tuple[Clock, Engine, Gateway, httpx2.AsyncClient, RefreshingBearer]:
    clock = Clock()
    engine, gateway = Engine(clock), Gateway()
    refresh_client = httpx2.AsyncClient(transport=httpx2.MockTransport(engine.handle))
    auth = RefreshingBearer(
        SecretStr("tok-0"),
        expires_at=T0 + timedelta(minutes=5),
        refresh_url=REFRESH_URL,
        client=refresh_client,
        clock=clock,
    )
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle), auth=auth)
    return clock, engine, gateway, client, auth


def test_the_token_is_sent_as_is_until_half_its_life_then_renewed() -> None:
    async def scenario() -> None:
        clock, engine, gateway, client, auth = world()
        await client.post("https://gw/mcp")
        clock.now = T0 + timedelta(minutes=2)
        await client.post("https://gw/mcp")
        assert engine.presented == []
        clock.now = T0 + timedelta(minutes=2, seconds=30)
        await client.post("https://gw/mcp")
        assert engine.presented == ["tok-0"]
        assert gateway.seen == ["Bearer tok-0", "Bearer tok-0", "Bearer tok-1"]
        assert auth.token.get_secret_value() == "tok-1"
        assert auth.expires_at == clock.now + timedelta(minutes=5)

    asyncio.run(scenario())


def test_concurrent_requests_renew_once() -> None:
    async def scenario() -> None:
        clock, engine, gateway, client, _ = world()
        clock.now = T0 + timedelta(minutes=4)
        await asyncio.gather(*(client.post("https://gw/mcp") for _ in range(5)))
        assert engine.presented == ["tok-0"]
        assert gateway.seen == ["Bearer tok-1"] * 5

    asyncio.run(scenario())


def test_a_refusal_stops_the_asking_and_keeps_the_dying_token() -> None:
    async def scenario() -> None:
        clock, engine, gateway, client, auth = world()
        engine.answer = 403
        clock.now = T0 + timedelta(minutes=3)
        await client.post("https://gw/mcp")
        clock.now = T0 + timedelta(minutes=4)
        await client.post("https://gw/mcp")
        assert engine.presented == ["tok-0"]
        assert auth.refused
        assert gateway.seen == ["Bearer tok-0", "Bearer tok-0"]

    asyncio.run(scenario())


def test_a_network_failure_is_retried_after_a_pause() -> None:
    async def scenario() -> None:
        clock, engine, gateway, client, auth = world()
        engine.fail_network = True
        clock.now = T0 + timedelta(minutes=3)
        await client.post("https://gw/mcp")
        engine.fail_network = False
        await client.post("https://gw/mcp")
        assert engine.presented == []
        clock.now += RETRY_AFTER
        await client.post("https://gw/mcp")
        assert engine.presented == ["tok-0"]
        assert not auth.refused
        assert gateway.seen[-1] == "Bearer tok-1"

    asyncio.run(scenario())
