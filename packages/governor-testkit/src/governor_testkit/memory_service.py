"""A stand-in memory-service for engine tests: ``recall_memory`` and ``remember`` over MCP (plan 4.3).

Mount :meth:`FakeMemoryService.server` on a
:class:`~governor_testkit.gateway.FakeGateway` as the shared target
``memory`` (``run_id=None``), and the engine's priming and outbox calls
reach it through the gateway's role policy, as they reach the real service.
It answers in memory-service's shapes (``items`` for a recall; ``id``,
``stored`` and ``redactions`` for a write; an error result with a
``refusal_code``), and can be told to fail.

It does not see the caller's token, so it keeps one pool of items for every
scope and checks no ``sub``: memory-service's own tests prove the scope and
the write checks, and the compose stack proves them through agentgateway.
Tests read the token's claims from the issuer instead.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import mcp_types as types
from mcp.server import Server
from mcp.server.context import ServerRequestContext

from governor_core.memory import RECALL_MEMORY, REMEMBER
from governor_core.types.json import JsonObject, JsonValue
from governor_mcp_kit.schemas import ToolOutput
from governor_mcp_kit.server import call_result

__all__ = ["FakeMemoryService", "RememberedItem"]

_SCHEMA: JsonObject = {"type": "object", "additionalProperties": True}


@dataclass(frozen=True, slots=True)
class RememberedItem:
    """One stored write."""

    id: str
    arguments: JsonObject


@dataclass(slots=True)
class FakeMemoryService:
    """The service's state, and switches that make it fail.

    - ``unavailable``: the next this many writes answer ``memory_unavailable``
      (the outbox retries them).
    - ``refuse_with``: every write answers this refusal code.
    - ``drop``: every write is answered ``stored: false``, as a triage drop.
    - ``recall_error``: every recall answers an error result.
    """

    unavailable: int = 0
    refuse_with: str | None = None
    drop: bool = False
    recall_error: bool = False
    stored: dict[str, RememberedItem] = field(default_factory=dict)
    """Stored writes, by idempotency key."""
    writes: list[JsonObject] = field(default_factory=list)
    """Every write's arguments, in order, retries and refusals included."""
    recalls: list[JsonObject] = field(default_factory=list)
    """Every recall's arguments, in order."""
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(1))

    def server(self) -> Server[Any]:
        """A fresh MCP server over this state (mount one per gateway)."""

        async def list_tools(
            ctx: ServerRequestContext[Any], params: types.PaginatedRequestParams | None
        ) -> types.ListToolsResult:
            return types.ListToolsResult(
                tools=[
                    types.Tool(name=RECALL_MEMORY.tool, input_schema=_SCHEMA),
                    types.Tool(name=REMEMBER.tool, input_schema=_SCHEMA),
                ]
            )

        async def call_tool(
            ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
        ) -> types.CallToolResult:
            arguments: JsonObject = dict(params.arguments or {})
            if params.name == RECALL_MEMORY.tool:
                return call_result(self._recall(arguments))
            if params.name == REMEMBER.tool:
                return call_result(self._remember(arguments))
            return call_result(ToolOutput.error(f"Unknown tool {params.name}", "unknown_tool"))

        return Server("memory", on_list_tools=list_tools, on_call_tool=call_tool)

    def _recall(self, arguments: JsonObject) -> ToolOutput:
        self.recalls.append(arguments)
        if self.recall_error:
            return ToolOutput.error("The memory store is unavailable.", "memory_unavailable")
        k = arguments.get("k", 5)
        kinds = arguments.get("kinds") or []
        items: list[JsonValue] = [
            {
                "id": item.id,
                "kind": item.arguments["kind"],
                "content": item.arguments["content"],
                "evidence": item.arguments.get("evidence", {}),
                "source_hash": item.arguments.get("source_hash"),
                "score": 1.0,
            }
            for item in self.stored.values()
            if not kinds or (isinstance(kinds, list) and item.arguments["kind"] in kinds)
        ]
        limit = k if isinstance(k, int) else 5
        return ToolOutput(message=f"{len(items[:limit])} recalled.", data={"items": items[:limit]})

    def _remember(self, arguments: JsonObject) -> ToolOutput:
        self.writes.append(arguments)
        if self.unavailable > 0:
            self.unavailable -= 1
            return ToolOutput.error("The memory store is unavailable.", "memory_unavailable")
        if self.refuse_with is not None:
            return ToolOutput.error("Refused.", self.refuse_with)
        if self.drop:
            return ToolOutput(
                message="Not stored: triage found the item not durable and specific.",
                data={"id": None, "stored": False, "redactions": 0, "triage": {"action": "deny"}},
            )
        key = arguments.get("idempotency_key")
        assert isinstance(key, str)
        existing = self.stored.get(key)
        if existing is None:
            existing = RememberedItem(id=f"mem-{next(self._ids)}", arguments=arguments)
            self.stored[key] = existing
        return ToolOutput(
            message=f"Remembered as {existing.id}.",
            data={"id": existing.id, "stored": True, "redactions": 0},
        )
