"""Raw MCP-over-streamable-HTTP client for spike S2 (throwaway code; a copy of S1's).

The spike talks JSON-RPC by hand rather than through an MCP SDK client so
that every status code, header and error body is visible as evidence.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-06-18"
_ids = itertools.count(1)


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: Any
    raw: str

    def wire(self) -> dict[str, Any]:
        """The parts of the reply worth recording as evidence."""
        keep = {
            "content-type",
            "www-authenticate",
            "mcp-session-id",
            "x-ratelimit-limit",
            "x-ratelimit-remaining",
        }
        return {
            "http_status": self.status,
            "headers": {k: v for k, v in self.headers.items() if k in keep},
            "body": self.body if self.body is not None else self.raw[:500],
        }


def _parse(resp: httpx.Response) -> Reply:
    text = resp.text
    body: Any = None
    ctype = resp.headers.get("content-type", "")
    try:
        if "text/event-stream" in ctype:
            datas = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
            body = json.loads(datas[-1]) if datas else None
        elif text:
            body = json.loads(text)
    except json.JSONDecodeError:
        body = None
    return Reply(resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, body, text)


@dataclass
class Session:
    url: str
    token: str | None
    client: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=15))
    session_id: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def _headers(self) -> dict[str, str]:
        h = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": PROTOCOL_VERSION,
        }
        if self.token:
            h["authorization"] = f"Bearer {self.token}"
        if self.session_id:
            h["mcp-session-id"] = self.session_id
        return {**h, **self.extra_headers}

    def rpc(
        self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False
    ) -> Reply:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            msg["id"] = next(_ids)
        return _parse(self.client.post(self.url, headers=self._headers(), json=msg))

    def initialize(self) -> Reply:
        reply = self.rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "spike-s2", "version": "0"},
            },
        )
        if reply.status == 200:
            self.session_id = reply.headers.get("mcp-session-id")
            self.rpc("notifications/initialized", notify=True)
        return reply

    def list_tools(self) -> Reply:
        return self.rpc("tools/list", {})

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Reply:
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})


def tool_names(reply: Reply) -> list[str]:
    if not isinstance(reply.body, dict) or "result" not in reply.body:
        return []
    return sorted(t["name"] for t in reply.body["result"].get("tools", []))


def tool_payload(reply: Reply) -> dict[str, Any] | None:
    """The stub's JSON answer from a successful tools/call, if any."""
    if not isinstance(reply.body, dict):
        return None
    result = reply.body.get("result") or {}
    for block in result.get("content", []):
        if block.get("type") == "text":
            try:
                parsed = json.loads(block["text"])
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None
