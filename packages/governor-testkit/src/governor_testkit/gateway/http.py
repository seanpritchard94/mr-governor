"""The fake gateway over streamable HTTP, shaped like agentgateway (plan 1.5).

:class:`~governor_testkit.gateway.FakeGateway` is reached in process. A
``ToolSession`` adapter that speaks MCP over HTTP needs a gateway on a
socket instead, and one that looks like agentgateway on the wire (decision
record 0001), so :class:`HttpGateway` serves the same policy model on
``127.0.0.1``:

- one MCP endpoint per run, ``/runs/<run_id>/mcp``; a token for another run
  gets HTTP 403 ``text/plain`` "authorization failed", and an unknown or
  expired token HTTP 401, before any MCP handling;
- tools listed as ``<target>_<tool>``;
- a call the role refuses gets JSON-RPC ``-32602 "unknown resource"``;
- a job handle is passed back to the caller, which polls the job-status
  tool itself (the in-process gateway polls for its sessions instead).

Every call is still recorded on the gateway's
:class:`~governor_testkit.stores.FakeCallLog`. A job-status poll made by the
caller is recorded like any call. Plain HTTP only: TLS is the compose
stack's (plan 1.7).
"""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import uvicorn
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import (
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)
from starlette.types import ASGIApp, Receive, Scope, Send

from governor_core.policy.model import PolicyModel
from governor_core.policy.names import QualifiedTool
from governor_core.ports.tools import ToolAuthorizationError, ToolSessionError
from governor_core.types.tools import ToolCall, ToolResult
from governor_testkit.credentials import FakeCredentialIssuer
from governor_testkit.gateway.fake import FakeGateway, McpServer
from governor_testkit.gateway.jobs import JobHandle, JobProtocol
from governor_testkit.stores import FakeCallLog

__all__ = ["HttpGateway", "serve_asgi", "serve_http_gateway"]

_ENDPOINT = re.compile(r"^/runs/(?P<run>[^/]+)/mcp/?$")
_INNER_PATH = "/mcp"


@dataclass(frozen=True, slots=True)
class _PassJobsThrough(JobProtocol):
    """Never recognises a job handle, so the handle reaches the HTTP caller."""

    def handle(self, result: ToolResult) -> JobHandle | None:
        return None


class HttpGateway:
    """The fake gateway's policy model, served the way agentgateway serves it."""

    def __init__(
        self,
        policy: PolicyModel,
        issuer: FakeCredentialIssuer,
        *,
        call_log: FakeCallLog | None = None,
    ) -> None:
        self.issuer = issuer
        self.inner = FakeGateway(policy, issuer=issuer, call_log=call_log, jobs=_PassJobsThrough())

    @property
    def call_log(self) -> FakeCallLog:
        return self.inner.call_log

    def mount(self, target: str, server: McpServer, *, run_id: str | None = None) -> None:
        self.inner.mount(target, server, run_id=run_id)

    def asgi_app(self) -> ASGIApp:
        return _GatewayApp(
            self, self._mcp_server().streamable_http_app(streamable_http_path=_INNER_PATH)
        )

    # ----- the MCP side ---------------------------------------------------------

    def _mcp_server(self) -> Server[Any]:
        gateway = self.inner

        async def list_tools(
            ctx: ServerRequestContext[Any, Any], params: PaginatedRequestParams | None
        ) -> ListToolsResult:
            async with gateway.session(_token(ctx)) as session:
                specs = await session.list_tools()
            tools = []
            for spec in specs:
                name = QualifiedTool.parse(spec.name)
                tools.append(
                    Tool(
                        name=f"{name.target}_{name.tool}",
                        description=spec.description,
                        input_schema=spec.input_schema,
                        output_schema=spec.output_schema,
                    )
                )
            return ListToolsResult(tools=tools)

        async def call_tool(
            ctx: ServerRequestContext[Any, Any], params: CallToolRequestParams
        ) -> CallToolResult:
            target, sep, tool = params.name.partition("_")
            if not sep:
                raise MCPError(-32602, "unknown resource")
            call = ToolCall(id="http", name=f"{target}/{tool}", arguments=params.arguments or {})
            try:
                async with gateway.session(_token(ctx)) as session:
                    result = await session.call_tool(call)
            except ToolAuthorizationError:
                raise MCPError(-32602, "unknown resource") from None
            except (ToolSessionError, ValueError) as exc:
                # A malformed name the gateway cannot route: agentgateway's -32603.
                raise MCPError(-32603, f"failed to send message: {exc}") from None
            return CallToolResult(
                content=[TextContent(type="text", text=result.text)] if result.text else [],
                structured_content=result.structured_content,
                is_error=result.is_error,
            )

        return Server("fake-agentgateway", on_list_tools=list_tools, on_call_tool=call_tool)


def _token(ctx: ServerRequestContext[Any, Any]) -> str:
    request = ctx.request
    headers = getattr(request, "headers", None)
    value = headers.get("authorization", "") if headers is not None else ""
    return str(value).removeprefix("Bearer ").strip()


class _GatewayApp:
    """Authenticates and binds the run in front of the MCP app, as agentgateway does."""

    def __init__(self, gateway: HttpGateway, mcp_app: ASGIApp) -> None:
        self._gateway = gateway
        self._mcp_app = mcp_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._mcp_app(scope, receive, send)  # lifespan
            return
        path: str = scope["path"]
        if path == "/healthz":
            await _plain(send, 200, "ok")
            return
        match = _ENDPOINT.match(path)
        if match is None:
            await _plain(send, 404, "route not found")
            return
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        token = headers.get("authorization", "").removeprefix("Bearer ").strip()
        issuer = self._gateway.issuer
        claims = issuer.claims(token)
        if claims is None or issuer.now() >= claims.expires_at:
            await _plain(send, 401, "authentication failed")
            return
        if claims.run_id != match.group("run"):
            await _plain(send, 403, "authorization failed")
            return
        await self._mcp_app(
            {**scope, "path": _INNER_PATH, "raw_path": _INNER_PATH.encode()}, receive, send
        )


async def _plain(send: Send, status: int, text: str) -> None:
    body = text.encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"text/plain"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


@contextmanager
def serve_http_gateway(gateway: HttpGateway) -> Iterator[str]:
    """Serve ``gateway`` on an ephemeral localhost port; yields its base URL."""
    with serve_asgi(gateway.asgi_app(), name="fake HTTP gateway") as url:
        yield url


@contextmanager
def serve_asgi(app: ASGIApp, *, name: str = "ASGI app", host: str = "127.0.0.1") -> Iterator[str]:
    """Serve ``app`` with uvicorn on an ephemeral port, in a thread; yields its base URL.

    The app runs on the thread's own event loop, as a separate service would.
    ``host`` is the address to listen on: loopback by default, or ``0.0.0.0``
    for a container to reach (the policy suite's stub targets). The URL
    always names ``127.0.0.1``.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(app, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError(f"the {name} did not start")
            time.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
