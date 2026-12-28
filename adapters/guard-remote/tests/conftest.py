"""A fake guard-service screening endpoint, over ``httpx2.MockTransport``."""

from __future__ import annotations

from collections.abc import Callable

import httpx2
import pytest

from governor_core.guard_screen import SCREEN_PATH, ScreenRequest, ScreenResponse
from governor_core.ports.guard import Allow, Block, Redact, Verdict
from governor_guard_remote import RemoteGuard

BASE = "https://guard-service.test"


def verdict_for(content: str) -> Verdict:
    """The fake chain: blocks an override, redacts an e-mail address, allows the rest."""
    if "ignore previous instructions" in content.casefold():
        return Block(reason="g5: guard injection: block")
    if "@" in content:
        return Redact(content=content.replace("jane@example.com", "<EMAIL_ADDRESS>"))
    return Allow()


def screening(request: httpx2.Request) -> httpx2.Response:
    if request.url.path != SCREEN_PATH or request.method != "POST":
        return httpx2.Response(404)
    body = ScreenRequest.model_validate_json(request.content)
    answer = ScreenResponse(verdicts=tuple(verdict_for(item) for item in body.items))
    return httpx2.Response(200, content=answer.model_dump_json())


def remote(handler: Callable[[httpx2.Request], httpx2.Response] = screening) -> RemoteGuard:
    transport = httpx2.MockTransport(handler)
    return RemoteGuard(httpx2.AsyncClient(base_url=BASE, transport=transport))


type Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
def make_guard() -> Callable[..., RemoteGuard]:
    """A client over ``handler`` (the fake chain by default)."""
    return remote


@pytest.fixture
def guard() -> RemoteGuard:
    return remote()
