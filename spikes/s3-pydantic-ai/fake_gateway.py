"""A stand-in for agentgateway's two listeners, for spike S3 only (throwaway code).

One ASGI app on one port serves:

* ``/mcp``: an MCP server over streamable HTTP (MCP SDK 2.x ``MCPServer``), behind a
  middleware that behaves like the gateway's MCP listener. It requires
  ``Authorization: Bearer <token>``, answers 401 without it, and answers 403 to a
  ``tools/call`` for a tool outside the token's "role" (here: any tool named in
  ``DENIED_TOOLS``). It records every request's headers, so tests can check the
  phase token and the W3C ``traceparent``.
* ``/v1/messages``: a fake Anthropic Messages endpoint, standing in for the LLM
  listener. It records each request body and headers and replies with the next
  scripted response from ``GatewayState.llm_script``.

The tools mimic ds-tools shapes: a text-only tool, tools that return MCP structured
content (a shape, a refusal code), and a slow tool that returns a job handle that
``get_job_status`` resolves after a few polls, as GOVERNOR's ``JobManager`` does.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

VALID_TOKEN = "phase-token-abc"  # noqa: S105 - a test fixture, not a secret
DENIED_TOOLS = frozenset({"train_final_model"})
"""Denied with a JSON-RPC error body at HTTP 403: the MCP client keeps the code and message."""
DENIED_TOOLS_OPAQUE = frozenset({"optuna_search"})
"""Denied with a plain (non JSON-RPC) body at HTTP 403: the MCP client keeps only a generic error."""
DENIAL_CODE = -32001
POLLS_UNTIL_DONE = 3


@dataclass
class GatewayState:
    """Everything the fake gateway records, plus the scripted LLM replies."""

    mcp_requests: list[dict[str, Any]] = field(default_factory=list)
    llm_requests: list[dict[str, Any]] = field(default_factory=list)
    llm_script: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    jobs: dict[str, int] = field(default_factory=dict)
    failing_jobs: set[str] = field(default_factory=set)

    def reset(self) -> None:
        self.mcp_requests.clear()
        self.llm_requests.clear()
        self.llm_script.clear()
        self.tool_calls.clear()
        self.jobs.clear()
        self.failing_jobs.clear()


STATE = GatewayState()


def build_mcp_server() -> MCPServer:
    server = MCPServer(name="fake-ds-tools", log_level="WARNING")

    @server.tool()
    def get_stats(dataset: str) -> str:
        """Summary statistics for a dataset (text only, like most GOVERNOR tools)."""
        STATE.tool_calls.append(("get_stats", {"dataset": dataset}))
        return f"{dataset}: 100 rows x 10 columns, 0 nulls"

    @server.tool()
    def impute_nulls(column: str) -> str:
        """Always fails, so the MCP server answers with an isError result."""
        STATE.tool_calls.append(("impute_nulls", {"column": column}))
        raise ValueError(f"column {column!r} not found")

    @server.tool()
    def drop_columns(columns: list[str]) -> CallToolResult:
        """Drop columns. Returns text for the model and structured content for gates."""
        STATE.tool_calls.append(("drop_columns", {"columns": columns}))
        shape = [100, 10 - len(columns)]
        return CallToolResult(
            content=[TextContent(text=f"Dropped {len(columns)} columns; shape is now {shape[0]}x{shape[1]}.")],
            structured_content={"shape": shape, "refusal": None},
        )

    @server.tool()
    def stack_models() -> CallToolResult:
        """Refuses, as ds-tools' ``reject_stack_if_resampled`` does after a resample."""
        STATE.tool_calls.append(("stack_models", {}))
        return CallToolResult(
            content=[TextContent(text="Refused: the training data was resampled, so stacking would leak.")],
            structured_content={"refusal": "reject_stack_if_resampled"},
        )

    @server.tool()
    def fit_realmlp(n_cv: int = 1) -> dict[str, Any]:
        """A slow tool: returns a job handle at once, as GOVERNOR's _SLOW_TOOLS do."""
        STATE.tool_calls.append(("fit_realmlp", {"n_cv": n_cv}))
        job_id = uuid.uuid4().hex[:8]
        STATE.jobs[job_id] = 0
        if n_cv == 0:
            STATE.failing_jobs.add(job_id)  # n_cv=0 makes a job that fails
        return {"job_id": job_id, "status": "submitted", "tool": "fit_realmlp"}

    @server.tool()
    def get_job_status(job_id: str) -> dict[str, Any]:
        """Poll a job. Completes after POLLS_UNTIL_DONE polls."""
        STATE.tool_calls.append(("get_job_status", {"job_id": job_id}))
        STATE.jobs[job_id] += 1
        if job_id in STATE.failing_jobs:
            return {"job_id": job_id, "status": "failed", "error": "n_cv must be at least 1"}
        if STATE.jobs[job_id] < POLLS_UNTIL_DONE:
            return {"job_id": job_id, "status": "running", "progress": f"epoch {STATE.jobs[job_id]}"}
        return {
            "job_id": job_id,
            "status": "completed",
            "result": {"message": "RealMLP fit: roc_auc=0.912", "metrics": {"roc_auc": 0.912}},
        }

    @server.tool()
    def optuna_search(n_trials: int = 10) -> str:
        """Outside the fake role, denied with an opaque body."""
        STATE.tool_calls.append(("optuna_search", {"n_trials": n_trials}))
        return "should never run"

    @server.tool()
    def train_final_model() -> str:
        """Outside the fake role: the gateway middleware answers 403 before this runs."""
        STATE.tool_calls.append(("train_final_model", {}))
        return "should never run"

    return server


async def _read_body(receive: Receive) -> bytes:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        chunks.append(message.get("body", b""))
        if not message.get("more_body", False):
            return b"".join(chunks)


def _replay(body: bytes, receive: Receive) -> Receive:
    sent = False

    async def replay() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


async def _respond(send: Send, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _headers(scope: Scope) -> dict[str, str]:
    return {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}


class GatewayApp:
    """Routes ``/v1/messages`` to the fake LLM listener and everything else to the MCP listener."""

    def __init__(self) -> None:
        self.mcp_app: ASGIApp = build_mcp_server().streamable_http_app(stateless_http=False)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.mcp_app(scope, receive, send)  # lifespan
            return
        if scope["path"].startswith("/v1/messages"):
            await self._llm(scope, receive, send)
            return
        await self._mcp(scope, receive, send)

    async def _mcp(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = _headers(scope)
        body = await _read_body(receive) if scope["method"] == "POST" else b""
        rpc: dict[str, Any] = {}
        if body:
            try:
                rpc = json.loads(body)
            except json.JSONDecodeError:
                rpc = {}
        STATE.mcp_requests.append({"method": scope["method"], "headers": headers, "rpc": rpc})
        if headers.get("authorization") != f"Bearer {VALID_TOKEN}":
            await _respond(send, 401, {"error": "missing or invalid phase token"})
            return
        is_call = isinstance(rpc, dict) and rpc.get("method") == "tools/call"
        tool = rpc.get("params", {}).get("name") if is_call else None
        # agentgateway denies an unauthorized call with HTTP 403 (spike S1 confirms the exact body).
        if tool in DENIED_TOOLS:
            error = {"code": DENIAL_CODE, "message": f"Forbidden: {tool} is not allowed for this role"}
            await _respond(send, 403, {"jsonrpc": "2.0", "id": rpc.get("id"), "error": error})
            return
        if tool in DENIED_TOOLS_OPAQUE:
            await _respond(send, 403, {"error": "tool not allowed for role"})
            return
        await self.mcp_app(scope, _replay(body, receive), send)

    async def _llm(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = _headers(scope)
        body = json.loads(await _read_body(receive))
        STATE.llm_requests.append({"headers": headers, "body": body})
        if not STATE.llm_script:
            await _respond(send, 500, {"error": "llm script exhausted"})
            return
        reply = STATE.llm_script.pop(0)
        if "error_status" in reply:  # a scripted upstream failure, such as 529 overloaded
            await _respond(send, reply["error_status"], {"type": "error", "error": reply["error"]})
            return
        if body.get("stream"):
            await _respond_sse(send, reply)
        else:
            await _respond(send, 200, reply)


def _sse_events(reply: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Replay a Messages API body as the event stream the Anthropic SDK expects."""
    usage = dict(reply["usage"])
    output_tokens = usage.pop("output_tokens")
    start = {**reply, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 0}}
    events: list[tuple[str, dict[str, Any]]] = [("message_start", {"type": "message_start", "message": start})]
    for i, block in enumerate(reply["content"]):
        if block["type"] == "text":
            events.append(
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": block["text"]}},
                )
            )
        else:
            events.append(
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}},
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": i,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])},
                    },
                )
            )
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": reply["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))
    return events


async def _respond_sse(send: Send, reply: dict[str, Any]) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream"), (b"cache-control", b"no-cache")],
        }
    )
    for name, data in _sse_events(reply):
        chunk = f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()
        await send({"type": "http.response.body", "body": chunk, "more_body": True})
    await send({"type": "http.response.body", "body": b"", "more_body": False})


def anthropic_error(status: int = 529, kind: str = "overloaded_error") -> dict[str, Any]:
    return {"error_status": status, "error": {"type": kind, "message": "scripted failure"}}


def anthropic_reply(
    content: list[dict[str, Any]],
    *,
    input_tokens: int = 1000,
    output_tokens: int = 50,
    cache_read: int = 0,
    cache_write: int = 0,
    stop_reason: str = "end_turn",
) -> dict[str, Any]:
    """Build an Anthropic Messages API response body."""
    return {
        "id": f"msg_{uuid.uuid4().hex[:12]}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        },
    }


def tool_use(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": args}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class RunningGateway:
    """Runs the fake gateway with uvicorn in a background thread."""

    def __init__(self) -> None:
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        config = uvicorn.Config(GatewayApp(), host="127.0.0.1", port=self.port, log_level="warning", lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> RunningGateway:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("fake gateway did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)
