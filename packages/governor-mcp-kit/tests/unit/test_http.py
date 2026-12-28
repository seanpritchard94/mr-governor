"""Serving over HTTPS: the MCP endpoint, the health endpoint and the container's probe."""

import asyncio
import socket
import ssl
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import pytest
import trustme
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import ValidationError

from governor_mcp_kit.fence import CALLER_SUB_HEADER
from governor_mcp_kit.healthcheck import probe
from governor_mcp_kit.http import ServeSettings, build_app, uvicorn_config
from governor_mcp_kit.protocol import marks_of
from governor_mcp_kit.schemas import ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def tls(tmp_path: Path) -> tuple[ServeSettings, trustme.CA]:
    ca = trustme.CA()
    cert = ca.issue_cert("localhost", "127.0.0.1")
    cert.private_key_pem.write_to_path(str(tmp_path / "key.pem"))
    cert.cert_chain_pems[0].write_to_path(str(tmp_path / "cert.pem"))
    ca.cert_pem.write_to_path(str(tmp_path / "ca.pem"))
    settings = ServeSettings(
        host="127.0.0.1",
        port=free_port(),
        tls_cert_file=tmp_path / "cert.pem",
        tls_key_file=tmp_path / "key.pem",
        tls_ca_file=tmp_path / "ca.pem",
    )
    return settings, ca


@asynccontextmanager
async def serving(
    kit: KitServer, settings: ServeSettings, ready: list[bool]
) -> AsyncIterator[None]:
    server = uvicorn.Server(
        uvicorn_config(build_app(kit, settings, ready=lambda: ready[0]), settings)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await task


def test_a_kit_server_serves_mcp_and_health_over_https(
    tls: tuple[ServeSettings, trustme.CA],
) -> None:
    settings, ca = tls
    kit = KitServer("example")
    ready = [False]

    async def body() -> None:
        async with serving(kit, settings, ready):
            assert not await asyncio.to_thread(probe, settings), "503 until ready"
            ready[0] = True
            assert await asyncio.to_thread(probe, settings)
            context = ssl.create_default_context(cafile=str(settings.tls_ca_file))
            url = f"https://127.0.0.1:{settings.port}/mcp"
            async with httpx2.AsyncClient(verify=context) as http:
                async with Client(streamable_http_client(url, http_client=http)) as client:
                    tools = (await client.list_tools()).tools
                    status = await client.call_tool("get_job_status", {"job_id": "job-x"})
            assert marks_of(next(t for t in tools if t.name == "cancel_jobs").meta).engine_only
            assert status.structured_content is not None
            assert status.structured_content["status"] == "failed"
            # Plain HTTP to the TLS port does not get through.
            plain = settings.model_copy(update={"insecure_plaintext": True})
            assert not await asyncio.to_thread(probe, plain)

    asyncio.run(body())


def test_the_probe_without_a_ca_still_reaches_its_own_container(
    tls: tuple[ServeSettings, trustme.CA],
) -> None:
    settings, _ = tls
    unverified = settings.model_copy(update={"tls_ca_file": None})

    async def body() -> bool:
        async with serving(KitServer("example"), settings, [True]):
            return await asyncio.to_thread(probe, unverified)

    assert asyncio.run(body())


def test_settings_require_tls_unless_plaintext_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="HTTPS"):
        ServeSettings()
    with pytest.raises(ValidationError, match="both"):
        ServeSettings(tls_cert_file=Path("c.pem"))
    assert ServeSettings(insecure_plaintext=True).scheme == "http"
    monkeypatch.setenv("MRG_MCP_PORT", "9443")
    monkeypatch.setenv("MRG_MCP_INSECURE_PLAINTEXT", "true")
    assert ServeSettings().port == 9443


def test_the_fence_reads_the_caller_the_gateway_names_over_http(
    tls: tuple[ServeSettings, trustme.CA],
) -> None:
    """The ``x-mrg-caller-sub`` header reaches the fence through the real HTTP transport."""
    settings, _ = tls
    settings = settings.model_copy(update={"require_caller": True})
    kit = KitServer("example")

    @kit.tool(params=ToolParams, description="Write one key.")
    async def write(ctx: ToolContext, params: ToolParams) -> ToolOutput:
        await ctx.ledger.put("written", True)
        return ToolOutput(message="written")

    context = ssl.create_default_context(cafile=str(settings.tls_ca_file))
    url = f"https://127.0.0.1:{settings.port}/mcp"

    async def as_caller(sub: str, tool: str, arguments: dict[str, object]) -> bool:
        headers = {CALLER_SUB_HEADER: sub}
        async with httpx2.AsyncClient(verify=context, headers=headers) as http:
            async with Client(streamable_http_client(url, http_client=http)) as client:
                result = await client.call_tool(tool, arguments)
        return not result.is_error

    async def body() -> None:
        async with serving(kit, settings, [True]):
            assert await as_caller(
                "run-1/engine", "open_visit", {"visit": 1, "sub": "run-1/phase-1"}
            )
            assert not await as_caller("run-1/phase-0", "write", {}), "a stale visit's token"
            assert not await as_caller("", "write", {}), "no caller, and the server requires one"
            assert await as_caller("run-1/phase-1", "write", {})

    asyncio.run(body())
