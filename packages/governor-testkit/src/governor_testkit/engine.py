"""Fakes for driving the workflow engine in process (plan 1.4, and the parity suite in 1.8).

- :class:`GatewayLauncher` is a ``ToolServerLauncher`` that mounts a fresh
  MCP server per run on a :class:`~governor_testkit.gateway.FakeGateway`, as
  the Docker launcher starts one container per run.
- :class:`GatewaySessions` is the engine's ``ToolSessionFactory`` over the
  fake gateway.
- :class:`GatewayDispatcher` is a ``PhaseDispatcher`` whose visits are
  scripts: each opens a session with the visit's own token, so its calls
  are authorized by the visit's role and ``deny`` overlay, and every call is
  reported as a ``ToolCalled`` event, as the worker's event stream does.
- :func:`ledger_server` is a stand-in for an MCP-kit server (plan 1.1): a
  ledger of JSON values with the kit's engine-only control-plane tools
  (``open_visit``, ``cancel_jobs``, ``save_checkpoint``, ``load_checkpoint``) and plain
  ``put`` and ``get`` tools. Its checkpoint tools follow the contract the
  engine expects (see :mod:`governor_core.engine.workflow`), as the real kit
  (``governor_mcp_kit.server``) does. Unlike the kit, it does not refuse
  calls outside an open visit.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import itertools
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, HttpUrl, JsonValue, NonNegativeInt, SecretStr

from governor_core.budget import utc_now
from governor_core.engine.checkpoints import checkpoint_name
from governor_core.engine.dispatch import EventCallback
from governor_core.events import Origin, ToolCalled
from governor_core.ports.launcher import LaunchedTarget, LaunchRequest
from governor_core.ports.run_store import EntryNotFoundError, RunStore, StoredRef, StoreTree
from governor_core.ports.runtime import PhaseOutcome, PhaseSpec
from governor_core.ports.tools import ToolSession
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_testkit.gateway.fake import FakeGateway, McpServer

__all__ = [
    "GatewayDispatcher",
    "GatewayLauncher",
    "GatewaySessions",
    "Ledger",
    "ServerState",
    "VisitScript",
    "ledger_server",
]

type Ledger = dict[str, JsonValue]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Opened(_Model):
    visit: int
    sub: str


class Closed(_Model):
    visit: int
    cancelled_jobs: int = 0


class Saved(_Model):
    name: str
    sha256: str


class Loaded(_Model):
    keys: list[str]
    skipped: list[str]


class Value(_Model):
    key: str
    value: JsonValue


@dataclass(slots=True)
class ServerState:
    """What one launched stand-in server keeps, for tests to inspect."""

    ledger: Ledger
    opened_visits: list[int] = field(default_factory=list)
    closed_visits: list[int] = field(default_factory=list)
    saved: list[str] = field(default_factory=list)
    loaded: list[Loaded] = field(default_factory=list)


def ledger_server(
    name: str,
    *,
    run_id: str,
    store: RunStore,
    ledger: Ledger | None = None,
    state: ServerState | None = None,
) -> tuple[MCPServer, ServerState]:
    """A fresh stand-in kit server for ``run_id`` and the state tests can read.

    Add domain tools with ``@server.tool()`` on the returned server.
    """
    server: MCPServer = MCPServer(name, log_level="WARNING")
    kept = state or ServerState(ledger=ledger if ledger is not None else {})

    @server.tool(description="Open the visit, so fenced tools accept calls.")
    def open_visit(visit: int, sub: str) -> Opened:
        kept.opened_visits.append(visit)
        return Opened(visit=visit, sub=sub)

    @server.tool(description="Cancel the run's unfinished jobs and close the visit.")
    def cancel_jobs(visit: int) -> Closed:
        kept.closed_visits.append(visit)
        return Closed(visit=visit)

    @server.tool(description="Write the ledger to the run's checkpoint tree.")
    async def save_checkpoint(
        phase: str, phase_index: NonNegativeInt, visit: NonNegativeInt
    ) -> Saved:
        data = json.dumps(kept.ledger, sort_keys=True).encode()
        entry = checkpoint_name(phase_index, phase, visit)
        await store.write(StoredRef(run_id=run_id, tree=StoreTree.CHECKPOINTS, name=entry), data)
        kept.saved.append(entry)
        return Saved(name=entry, sha256=hashlib.sha256(data).hexdigest())

    @server.tool(description="Restore the ledger from a committed checkpoint.")
    async def load_checkpoint(run_id: str, name: str, sha256: str, skip_keys: list[str]) -> Loaded:
        ref = StoredRef(run_id=run_id, tree=StoreTree.CHECKPOINTS, name=name)
        try:
            data = await store.read(ref)
        except EntryNotFoundError:
            raise ToolError(f"no checkpoint {ref}") from None
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ToolError(f"checkpoint {ref} does not match its committed hash")
        restored: Ledger = json.loads(data)
        skip = set(skip_keys)
        loaded = Loaded(
            keys=sorted(k for k in restored if k not in skip),
            skipped=sorted(k for k in restored if k in skip),
        )
        for key in loaded.keys:
            kept.ledger[key] = restored[key]
        kept.loaded.append(loaded)
        return loaded

    @server.tool(description="Store a value in the ledger.")
    def put(key: str, value: JsonValue) -> Value:
        kept.ledger[key] = value
        return Value(key=key, value=value)

    @server.tool(description="Read a value from the ledger.")
    def get(key: str) -> Value:
        if key not in kept.ledger:
            raise ToolError(f"no ledger key {key!r}")
        return Value(key=key, value=kept.ledger[key])

    return server, kept


type ServerFactory = Callable[[LaunchRequest], McpServer | Awaitable[McpServer]]
"""Builds the run's server: a stand-in ``MCPServer`` or a kit server's low-level ``Server``.

It may be a coroutine function, for a server that loads its data before it
serves (as ds-tools loads the run's dataset at start)."""


class GatewayLauncher:
    """Mounts ``servers(request)`` on the gateway for the run; unmounts it on removal.

    ``servers`` may return a :func:`ledger_server` stand-in or a real MCP-kit
    server (``KitServer.server``), as the example domain's tests do.
    ``base_url`` is where the run endpoints are served: the default names no
    host, for the in-process gateway; give an
    :class:`~governor_testkit.gateway.http.HttpGateway`'s URL to reach it over HTTP.
    """

    def __init__(
        self,
        gateway: FakeGateway,
        servers: ServerFactory,
        *,
        base_url: str = "http://gateway.invalid",
    ) -> None:
        self._gateway = gateway
        self._servers = servers
        self._base_url = base_url.rstrip("/")
        self.launched: list[LaunchRequest] = []
        self.running: dict[str, LaunchedTarget] = {}

    async def launch(self, request: LaunchRequest) -> LaunchedTarget:
        server = self._servers(request)
        if inspect.isawaitable(server):
            server = await server
        self._gateway.mount(request.target, server, run_id=request.run_id)
        self.launched.append(request)
        target = LaunchedTarget(
            run_id=request.run_id,
            target=request.target,
            endpoint=HttpUrl(f"{self._base_url}/runs/{request.run_id}/mcp"),
            handle=f"{request.run_id}/{request.target}",
        )
        self.running[target.handle] = target
        return target

    async def remove(self, target: LaunchedTarget) -> None:
        self._gateway.unmount(target.target, run_id=target.run_id)
        self.running.pop(target.handle, None)


class GatewaySessions:
    """Opens fake-gateway sessions; the endpoint's run comes from its ``/runs/<run>/`` path,
    and any other path is the shared endpoint."""

    def __init__(self, gateway: FakeGateway) -> None:
        self._gateway = gateway

    def open(self, endpoint: HttpUrl, token: SecretStr) -> AbstractAsyncContextManager[ToolSession]:
        return self._open(endpoint, token)

    @asynccontextmanager
    async def _open(self, endpoint: HttpUrl, token: SecretStr) -> AsyncIterator[ToolSession]:
        path = (endpoint.path or "").rstrip("/")
        parts = path.strip("/").split("/")
        run = parts[1] if len(parts) >= 2 and parts[0] == "runs" else None
        # A URL that names no run is the shared endpoint (``/mcp``).
        async with self._gateway.session(token, endpoint=run, shared=run is None) as session:
            yield session


class _ReportingSession:
    """Reports every call as a worker ``ToolCalled`` event."""

    def __init__(self, session: ToolSession, spec: PhaseSpec, on_event: EventCallback) -> None:
        self._session = session
        self._spec = spec
        self._on_event = on_event
        self._ids = itertools.count(1)

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        return await self._session.list_tools()

    async def call(self, tool: str, arguments: JsonObject | None = None) -> ToolResult:
        call = ToolCall(id=f"call-{next(self._ids)}", name=tool, arguments=arguments or {})
        return await self.call_tool(call)

    async def call_tool(self, call: ToolCall) -> ToolResult:
        result = await self._session.call_tool(call)
        self._on_event(
            ToolCalled(
                run_id=self._spec.run_id,
                origin=Origin.WORKER,
                occurred_at=utc_now(),
                phase=self._spec.phase,
                visit=self._spec.visit,
                call_id=call.id,
                tool=call.name,
                is_error=result.is_error,
                structured_content=result.structured_content,
                refusal_code=result.refusal_code,
            )
        )
        return result


type VisitScript = Callable[[PhaseSpec, _ReportingSession], Awaitable[PhaseOutcome]]
"""One scripted visit: make calls through the session, return the outcome."""


class GatewayDispatcher:
    """Runs each visit with ``script``, in a session opened with the visit's token."""

    def __init__(self, gateway: FakeGateway, script: VisitScript) -> None:
        self._sessions = GatewaySessions(gateway)
        self._script = script
        self.specs: list[PhaseSpec] = []
        self.cancelled: list[tuple[str, int]] = []

    async def dispatch(self, spec: PhaseSpec, on_event: EventCallback) -> PhaseOutcome:
        self.specs.append(spec)
        try:
            async with self._sessions.open(spec.mcp_url, spec.token) as session:
                return await self._script(spec, _ReportingSession(session, spec, on_event))
        except asyncio.CancelledError:
            self.cancelled.append((spec.phase, spec.visit))
            raise
