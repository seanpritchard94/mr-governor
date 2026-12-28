"""A ``ToolSession`` over MCP streamable HTTP, through the gateway's MCP listener (plan 1.5).

The session talks to one run's gateway endpoint (``/runs/<run_id>/mcp``,
decision record 0001) under one phase token, sent as a bearer token. It is
the worker's session, and the engine can use it for its own engine-role
calls too. It replaces GOVERNOR's ``MCPClient``, which spoke stdio to a
child process.

**Names.** agentgateway multiplexes its targets and shows each tool as
``<target>_<tool>``. Target names cannot hold ``_``, so the wire name splits
at its first ``_`` back into the qualified ``target/tool`` the port uses.

**Denials** (decision record 0001). A role or ``deny`` overlay denial is a
JSON-RPC error ``-32602 "unknown resource"``; a token for another run gets
HTTP 403; a call over the token's tool-call limit gets an error *result*
that the gateway marks with a header (plan 2.4), raised as
:class:`~governor_core.ports.tools.ToolLimitError`. The composition root
passes the gateway's table of denial shapes
(``governor_gateway_agentgateway.AGENTGATEWAY_DENIALS``), so this package
names no gateway adapter. MCP SDK 2.4 keeps a 403's status only when its body is a JSON-RPC
error (decision record 0003), so the session watches HTTP statuses itself
and classifies an error that followed a 403 as a denial. Calls on one
session are made one at a time, which keeps that attribution exact.

**Jobs.** A job handle is polled to its result inside ``call_tool``
(:class:`~governor_runtime.jobs.JobPolling`), so polling costs no model turn.
Tool calls themselves are never retried.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import NoReturn

import anyio
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp_types import CallToolResult, TextContent
from pydantic import SecretStr, ValidationError

from governor_core.policy.names import QualifiedTool
from governor_core.ports.tools import (
    GatewaySignature,
    RpcErrorReply,
    ToolAuthorizationError,
    ToolLimitError,
    ToolSessionError,
    is_denial,
    is_limit_refusal,
    qualified_name,
)
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_runtime.jobs import JobPolling, JobState

__all__ = [
    "DEFAULT_TIMEOUT",
    "McpToolSession",
    "from_wire_name",
    "open_mcp_session",
    "to_wire_name",
]

_log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx2.Timeout(30.0, read=300.0)
"""The MCP SDK's own defaults: 30 s to connect and write, 300 s to read."""

_WIRE_SEPARATOR = "_"

DEFAULT_JOBS = JobPolling()


def to_wire_name(tool: QualifiedTool) -> str:
    """agentgateway's name for ``tool``: ``<target>_<tool>``."""
    return f"{tool.target}{_WIRE_SEPARATOR}{tool.tool}"


def from_wire_name(name: str) -> QualifiedTool | None:
    """The qualified name behind an agentgateway tool name, or ``None`` if it is not one."""
    target, sep, tool = name.partition(_WIRE_SEPARATOR)
    if not sep:
        return None
    try:
        return QualifiedTool(target=target, tool=tool)
    except ValidationError:
        return None


class _StatusWatch:
    """Remembers, since the last reset, whether the gateway refused a request
    (401 or 403) and the headers of the last ``POST`` response (a JSON-RPC
    request's), where a gateway marks a limit refusal."""

    def __init__(self) -> None:
        self.refused: int | None = None
        self.headers: dict[str, str] = {}

    @property
    def forbidden(self) -> bool:
        return self.refused == 403

    def reset(self) -> None:
        self.refused = None
        self.headers = {}

    def describe(self) -> str:
        return f" (HTTP {self.refused})" if self.refused is not None else ""

    async def on_response(self, response: httpx2.Response) -> None:
        if response.status_code in (401, 403):
            self.refused = response.status_code
        if response.request.method == "POST":
            self.headers = dict(response.headers)


class McpToolSession:
    """One token's session with the gateway. Satisfies ``ToolSession``."""

    def __init__(
        self,
        client: Client,
        watch: _StatusWatch,
        jobs: JobPolling,
        denials: Iterable[GatewaySignature],
    ) -> None:
        self._client = client
        self._watch = watch
        self._jobs = jobs
        self._denials = tuple(denials)
        self._lock = anyio.Lock()

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        async with self._lock:
            self._watch.reset()
            specs: list[ToolSpec] = []
            cursor: str | None = None
            while True:
                try:
                    listing = await self._client.list_tools(cursor=cursor)
                except MCPError as exc:
                    self._raise_for(exc, None)
                except (httpx2.HTTPError, OSError) as exc:
                    raise ToolSessionError(
                        f"tools/list: the gateway connection failed: {exc}"
                    ) from exc
                for tool in listing.tools:
                    name = from_wire_name(tool.name)
                    if name is None:
                        _log.warning("Skipping tool %r: not a '<target>_<tool>' name.", tool.name)
                        continue
                    try:
                        specs.append(
                            ToolSpec(
                                name=str(name),
                                description=tool.description or "",
                                input_schema=dict(tool.input_schema),
                                output_schema=(
                                    dict(tool.output_schema)
                                    if tool.output_schema is not None
                                    else None
                                ),
                            )
                        )
                    except ValidationError:
                        _log.warning("Skipping tool %r: its schema is not an object.", tool.name)
                cursor = listing.next_cursor
                if cursor is None:
                    return tuple(specs)

    async def call_tool(self, call: ToolCall) -> ToolResult:
        tool = qualified_name(call.name)
        async with self._lock:
            result = await self._call(tool, call.arguments)
            handle = self._jobs.handle(result)
            if handle is None:
                return result
            return await self._poll(tool, handle.job_id)

    async def _call(self, tool: QualifiedTool, arguments: JsonObject) -> ToolResult:
        self._watch.reset()
        try:
            raw = await self._client.call_tool(to_wire_name(tool), dict(arguments))
        except MCPError as exc:
            self._raise_for(exc, tool)
        except (httpx2.HTTPError, OSError) as exc:
            raise ToolSessionError(f"{tool}: the gateway connection failed: {exc}") from exc
        result = _to_result(raw)
        if is_limit_refusal(
            is_error=result.is_error,
            text=result.text,
            headers=self._watch.headers,
            signatures=self._denials,
        ):
            raise ToolLimitError(tool, result.text)
        return result

    async def _poll(self, tool: QualifiedTool, job_id: str) -> ToolResult:
        jobs = self._jobs
        status_tool = QualifiedTool(target=tool.target, tool=jobs.status_tool)
        waited = 0.0
        failures = 0
        poll = 0
        while waited < jobs.max_wait_seconds:
            interval = jobs.interval(poll)
            await jobs.sleep(interval)
            waited += interval
            poll += 1
            try:
                polled = await self._call(status_tool, {"job_id": job_id})
            except ToolAuthorizationError:
                raise
            except ToolSessionError as exc:
                # A status read is idempotent, so a transport failure may be retried.
                failures += 1
                if failures >= jobs.max_poll_failures:
                    return ToolResult(
                        text=f"job {job_id} ({tool}): polling failed: {exc}", is_error=True
                    )
                continue
            failures = 0
            status = jobs.status(polled)
            if status is None:
                return ToolResult(
                    text=f"job {job_id} ({tool}): unreadable job status: {polled.text}",
                    is_error=True,
                )
            if status.status is JobState.COMPLETE:
                done = status.result
                if done is None:
                    return ToolResult()
                return ToolResult(
                    text=done.text,
                    structured_content=done.structured_content,
                    is_error=done.is_error,
                )
            if status.status in (JobState.FAILED, JobState.CANCELLED):
                return ToolResult(
                    text=status.error or f"job {job_id} {status.status.value}", is_error=True
                )
        return ToolResult(
            text=f"job {job_id} ({tool}) did not finish within {jobs.max_wait_seconds:.0f} s",
            is_error=True,
        )

    def _raise_for(self, exc: MCPError, tool: QualifiedTool | None) -> NoReturn:
        reply = RpcErrorReply(
            http_status=403 if self._watch.forbidden else 200,
            code=exc.code,
            message=exc.message,
        )
        if tool is not None and is_denial(reply, self._denials):
            raise ToolAuthorizationError(tool, reply.message or f"HTTP {reply.http_status}")
        where = str(tool) if tool is not None else "tools/list"
        raise ToolSessionError(
            f"{where}{self._watch.describe()}: JSON-RPC error {exc.code}: {exc.message}"
        )


def _to_result(raw: CallToolResult) -> ToolResult:
    parts = [
        block.text if isinstance(block, TextContent) else f"[{block.type} content]"
        for block in raw.content
    ]
    structured = raw.structured_content
    return ToolResult(
        text="\n".join(parts),
        structured_content=structured if isinstance(structured, dict) else None,
        is_error=bool(raw.is_error),
    )


def _only_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException | None:
    leaves: list[BaseException] = []
    pending: list[BaseException] = [group]
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        else:
            leaves.append(current)
    return leaves[0] if len(leaves) == 1 else None


@asynccontextmanager
async def open_mcp_session(
    url: str,
    token: SecretStr,
    *,
    denials: Iterable[GatewaySignature],
    jobs: JobPolling = DEFAULT_JOBS,
    timeout: httpx2.Timeout = DEFAULT_TIMEOUT,
    transport: httpx2.AsyncBaseTransport | None = None,
    verify: str | bool = True,
    auth: httpx2.Auth | None = None,
) -> AsyncIterator[McpToolSession]:
    """Open a session on the gateway endpoint ``url`` with the phase ``token``.

    ``denials`` are the gateway's denial shapes: a JSON-RPC error matching one
    raises :class:`~governor_core.ports.tools.ToolAuthorizationError`, and a
    result matching a limit refusal :class:`~governor_core.ports.tools.ToolLimitError`.
    ``auth`` replaces the fixed bearer header with one that can change, such
    as :class:`~governor_runtime.token_refresh.RefreshingBearer`, which
    renews the token through the engine.

    ``verify`` is a CA bundle path (the compose stack's development CA) or
    ``True`` for the system store. ``transport`` replaces the network, for
    tests. A failure to connect raises
    :class:`~governor_core.ports.tools.ToolSessionError`.
    """
    watch = _StatusWatch()
    # What the caller raised inside ``async with`` passes through unchanged:
    # only the session's own failures become ToolSessionError.
    from_caller: list[BaseException] = []
    try:
        async with AsyncExitStack() as stack:
            http = await stack.enter_async_context(
                httpx2.AsyncClient(
                    headers=(
                        {"Authorization": f"Bearer {token.get_secret_value()}"}
                        if auth is None
                        else None
                    ),
                    auth=auth,
                    timeout=timeout,
                    transport=transport,
                    verify=verify,
                    event_hooks={"response": [watch.on_response]},
                )
            )
            client = Client(
                streamable_http_client(url, http_client=http),
                mode="legacy",
                cache=None,
            )
            await stack.enter_async_context(client)
            try:
                yield McpToolSession(client, watch, jobs, denials)
            except BaseException as exc:
                from_caller.append(exc)
                raise
    except BaseExceptionGroup as group:
        # The SDK's task groups wrap errors; give the caller the error itself.
        leaf = _only_leaf(group)
        if leaf is None:
            raise
        if leaf in from_caller or not isinstance(leaf, Exception):
            raise leaf from None
        error = _session_error(url, leaf, watch)
        if error is leaf:
            raise leaf from None
        raise error from leaf
    except (MCPError, httpx2.HTTPError, OSError) as exc:
        if exc in from_caller:
            raise
        raise _session_error(url, exc, watch) from exc


def _session_error(url: str, exc: Exception, watch: _StatusWatch) -> Exception:
    """The error to raise for a failure that ended the session itself."""
    if isinstance(exc, ToolSessionError):
        return exc
    if isinstance(exc, (MCPError, httpx2.HTTPError, OSError)):
        detail = exc.message if isinstance(exc, MCPError) else str(exc)
        return ToolSessionError(f"MCP session at {url} failed{watch.describe()}: {detail}")
    return exc
