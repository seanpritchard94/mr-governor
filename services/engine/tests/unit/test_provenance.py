"""The engine's provenance registrar: the requests guard-service's provenance API takes."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import httpx2
import pytest

from governor_core.engine import ProvenanceRegistrar
from governor_engine.provenance import HttpProvenanceRegistrar, ProvenanceError


def registrar(handler: httpx2.MockTransport) -> HttpProvenanceRegistrar:
    return HttpProvenanceRegistrar(
        httpx2.AsyncClient(transport=handler, base_url="https://guard-service:8443")
    )


def test_it_registers_and_releases_a_visit() -> None:
    seen: list[tuple[str, str, object]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json={})

    provenance = registrar(httpx2.MockTransport(handle))
    assert isinstance(provenance, ProvenanceRegistrar)
    deadline = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    asyncio.run(provenance.register("run-1/phase-0", ["Prompt."], deadline))
    asyncio.run(provenance.release("run-1/phase-0"))
    assert seen == [
        (
            "PUT",
            "/v1/provenance",
            {
                "sub": "run-1/phase-0",
                "sections": ["Prompt."],
                "expires_at": "2026-12-28T12:00:00+00:00",
            },
        ),
        ("POST", "/v1/provenance/release", {"sub": "run-1/phase-0"}),
    ]


@pytest.mark.parametrize("status", [422, 500])
def test_a_refusal_raises(status: int) -> None:
    provenance = registrar(httpx2.MockTransport(lambda request: httpx2.Response(status)))
    with pytest.raises(ProvenanceError, match=str(status)):
        asyncio.run(provenance.register("s", [], None))


def test_an_unreachable_service_raises() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    with pytest.raises(ProvenanceError, match="unreachable"):
        asyncio.run(registrar(httpx2.MockTransport(refuse)).release("s"))
