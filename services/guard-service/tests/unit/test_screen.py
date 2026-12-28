"""The screening API for G5 and G6 (plan 6.5), through the app the entrypoint serves."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Protocol

import httpx2
import pytest

from governor_core.guard_chain import GuardMode
from governor_core.guard_screen import SCREEN_PATH, ScreenResponse
from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint, Redact
from governor_guard_service.wiring import GuardServiceRuntime

SUB = "run-1/engine"
G5_G6 = (GuardPoint.MEMORY_WRITE, GuardPoint.FINAL_OUTPUT)

# Any: JSON bodies, built field by field.
type Json = Any
type Factory = Callable[..., GuardServiceRuntime]


class Guarded(Protocol):
    BLOCK: str
    SECRET: str
    MASK: str
    seen: list[GuardInput]


def post(runtime: GuardServiceRuntime, body: Json) -> httpx2.Response:
    async def go() -> httpx2.Response:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=runtime.app), base_url="https://guard.invalid"
        ) as client:
            return await client.post(SCREEN_PATH, json=body)

    return asyncio.run(go())


def screen(point: GuardPoint, *items: str) -> Json:
    return {"point": point.value, "sub": SUB, "items": list(items)}


@pytest.mark.parametrize("point", G5_G6)
def test_each_item_gets_the_verdict_its_chain_acted_on(
    make_service: Factory, guard: Guarded, point: GuardPoint
) -> None:
    runtime = make_service(guard, points=G5_G6)
    clean, poisoned, secret = "age uses '?'", f"{guard.BLOCK} later runs", f"key {guard.SECRET}"
    response = post(runtime, screen(point, clean, poisoned, secret))
    assert response.status_code == 200, response.text
    answer = ScreenResponse.model_validate_json(response.content)
    allowed, blocked, redacted = answer.verdicts
    assert allowed == Allow()
    assert isinstance(blocked, Block)
    # Unlike the webhook, a redaction comes back as one: the caller writes it.
    assert redacted == Redact(content=f"key {guard.MASK}")
    assert {(i.point, i.sub) for i in guard.seen} == {(point, SUB)}


def test_a_shadow_chain_blocks_and_redacts_nothing(make_service: Factory, guard: Guarded) -> None:
    runtime = make_service(guard, points=G5_G6, mode=GuardMode.SHADOW)
    body = screen(GuardPoint.MEMORY_WRITE, f"{guard.BLOCK} x", f"key {guard.SECRET}")
    answer = ScreenResponse.model_validate_json(post(runtime, body).content)
    assert answer.verdicts == (Allow(), Allow())
    assert len(guard.seen) == 2  # screened, and recorded, all the same


def test_a_point_with_no_chain_blocks(make_service: Factory, guard: Guarded) -> None:
    runtime = make_service(guard, points=(GuardPoint.MEMORY_WRITE,))
    answer = ScreenResponse.model_validate_json(
        post(runtime, screen(GuardPoint.FINAL_OUTPUT, "a report")).content
    )
    [verdict] = answer.verdicts
    assert isinstance(verdict, Block)
    assert guard.seen == []


@pytest.mark.parametrize(
    "point",
    [GuardPoint.INBOUND_CONTEXT, GuardPoint.LLM_REQUEST, GuardPoint.LLM_RESPONSE],
)
def test_the_gateways_points_are_refused(
    make_service: Factory, guard: Guarded, point: GuardPoint
) -> None:
    """G1 to G4 need the visit's provenance, which only the gateway's hooks have."""
    runtime = make_service(guard)
    response = post(runtime, screen(point, "x"))
    assert response.status_code == 422
    assert guard.seen == []


@pytest.mark.parametrize(
    "body",
    [
        {"point": "g5", "items": []},
        {"point": "g5", "items": ["x"], "scope": "other"},
        {"point": "g9", "items": ["x"]},
        {"items": ["x"]},
    ],
    ids=["no-items", "unknown-field", "unknown-point", "no-point"],
)
def test_a_body_that_does_not_parse_is_refused(
    make_service: Factory, guard: Guarded, body: Json
) -> None:
    response = post(make_service(guard, points=G5_G6), body)
    assert response.status_code == 422
    assert guard.seen == []


def test_a_guard_that_fails_blocks_its_item(make_service: Factory) -> None:
    class Broken:
        async def check(self, input: GuardInput) -> Allow:
            raise RuntimeError("down")

    runtime = make_service(Broken(), points=G5_G6)
    answer = ScreenResponse.model_validate_json(
        post(runtime, screen(GuardPoint.MEMORY_WRITE, "x")).content
    )
    [verdict] = answer.verdicts
    assert isinstance(verdict, Block)
