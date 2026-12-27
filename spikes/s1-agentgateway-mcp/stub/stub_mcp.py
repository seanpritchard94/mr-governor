"""Stub MCP target for spike S1 (throwaway code).

One image plays every target in the spike. ``TOOLSET`` picks the tools:

- ``ds-tools``: a few data-science-shaped tools, plus engine-only tools and a
  job-status tool, so role rules have something to allow and deny.
- ``memory``: ``recall_memory`` and ``remember``.

Every tool answers with the server's name, the run it was started for and the
request headers it received, so the spike can see which container served a
call and whether the gateway forwarded the caller's token.
"""

from __future__ import annotations

import contextvars
import json
import os
from typing import Any

import uvicorn
from mcp.server.mcpserver import MCPServer

SERVER_NAME = os.environ.get("SERVER_NAME", "stub")
RUN_ID = os.environ.get("RUN_ID", "")
TOOLSET = os.environ.get("TOOLSET", "ds-tools")
PORT = int(os.environ.get("PORT", "8000"))

_headers: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("headers")

server = MCPServer(name=SERVER_NAME)


def _answer(tool: str, **extra: Any) -> str:
    headers = _headers.get({})
    auth = headers.get("authorization", "")
    return json.dumps(
        {
            "server": SERVER_NAME,
            "run_id": RUN_ID,
            "tool": tool,
            "authorization_forwarded": bool(auth),
            "authorization_prefix": auth[:16],
            "traceparent": headers.get("traceparent"),
            **extra,
        }
    )


if TOOLSET == "ds-tools":

    @server.tool(description="List the datasets loaded in this run.")
    def list_datasets() -> str:
        return _answer("list_datasets", datasets=["train", "test"])

    @server.tool(description="Summary statistics for one column.")
    def get_stats(column: str) -> str:
        return _answer("get_stats", column=column)

    @server.tool(description="Cast a column to a new dtype.")
    def cast_dtype(column: str, dtype: str) -> str:
        return _answer("cast_dtype", column=column, dtype=dtype)

    @server.tool(description="Resample the training data.")
    def resample(strategy: str) -> str:
        return _answer("resample", strategy=strategy)

    @server.tool(description="Fit a model (slow tool, returns a job handle).")
    def fit_model(family: str) -> str:
        return _answer("fit_model", family=family, job_id="job-1")

    @server.tool(description="Status of a background job.")
    def get_job_status(job_id: str) -> str:
        return _answer("get_job_status", job_id=job_id, status="done")

    @server.tool(description="Engine only: write a checkpoint.")
    def save_checkpoint(phase: str) -> str:
        return _answer("save_checkpoint", phase=phase)

    @server.tool(description="Engine only: seed the run configuration.")
    def seed_run_config(goal: str) -> str:
        return _answer("seed_run_config", goal=goal)

elif TOOLSET == "memory":

    @server.tool(description="Recall memories relevant to a query.")
    def recall_memory(query: str) -> str:
        return _answer("recall_memory", query=query, items=[])

    @server.tool(description="Engine only: store a memory item.")
    def remember(content: str) -> str:
        return _answer("remember", content=content)


def _app() -> Any:
    inner = server.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0")  # noqa: S104 (in a container)

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            if scope.get("path") == "/healthz":
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})
                return
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            _headers.set(headers)
        await inner(scope, receive, send)

    return app


if __name__ == "__main__":
    uvicorn.run(
        _app(),
        host="0.0.0.0",  # noqa: S104 (in a container)
        port=PORT,
        log_level="warning",
    )
