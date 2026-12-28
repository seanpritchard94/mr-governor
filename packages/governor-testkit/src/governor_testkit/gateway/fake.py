"""The fake gateway: an in-process MCP gateway that enforces the policy model.

It stands in for agentgateway in unit tests, contract tests and the per-PR
parity run (plan 0.6). It does what the real gateway does for the policy
model (architecture 7.1), against real MCP servers reached through the MCP
SDK, with every message put through JSON (:class:`WireTransport`):

- **Tokens.** A session opens with a token minted by a
  :class:`~governor_testkit.credentials.FakeCredentialIssuer`, or with its
  claims directly. An unknown or expired token is refused on every request
  (HTTP 401 at the gateway), which is not a denial: it raises
  :class:`~governor_core.ports.tools.ToolSessionError`.
- **Listing** shows a tool only if a reachable target serves it and the
  policy lets the token's role, less its ``deny`` overlay, list it. The
  ``catalog`` role lists every served tool, in the domain's catalog or not,
  as agentgateway's compiled rule does (plan 6.6), and can call none.
- **Calls** outside the role (or inside the overlay), and calls to a tool
  no reachable target serves, are refused as agentgateway refuses them:
  JSON-RPC ``-32602 "unknown resource"``, before any lookup, so a caller
  cannot probe for tools.
- **Run binding.** A target mounted for a run is reached only through that
  run's endpoint (``/runs/<run_id>/mcp``), and only with a token for that
  run. A token for another run gets HTTP 403 on every request. The shared
  endpoint (``/mcp``, ``shared=True``) routes only the shared targets, and
  only for the ``catalog`` role and engine roles (the outbox delivers there,
  plan 4.3); any other role gets HTTP 403.
- **Denials are classified on the wire shape.** The gateway builds the
  reply agentgateway would send (:class:`RpcErrorReply`) and the session
  turns it into an exception with
  :func:`~governor_core.ports.tools.is_denial` and
  :data:`~governor_gateway_agentgateway.AGENTGATEWAY_DENIALS`, as the real
  gateway adapter must, so the engine's tool facade is tested against the
  real denial shapes.
- **Jobs.** The session polls job handles itself (:class:`JobProtocol`).
  Each poll is authorized like any call and logged as a job-status call.
- **Call record.** Every call, allowed or refused, is appended to a
  :class:`~governor_testkit.stores.FakeCallLog` with the token's ``sub``
  and ``jti``, as the access log the ``CallLog`` port reads.

Simplifications: shared targets (mounted with no run) are reachable from
every endpoint, as the launcher's shared targets are (plan 4.4), unless
mounted ``on_runs=False`` (served on ``/mcp`` alone); a target
that is down is modelled by not mounting it, which is what agentgateway's
``failureMode: failOpen`` shows a session; tool-call limits keyed by ``sub`` are not enforced (the
engine's own budget check reads the call log); ``tools/list`` requests are
not logged.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, NoReturn

from mcp import Client
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from governor_core.budget import utc_now
from governor_core.policy.model import CATALOG_ROLE, Action, PolicyModel, RoleKind
from governor_core.policy.names import TARGET_PATTERN, QualifiedTool
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus
from governor_core.ports.tools import (
    RpcErrorReply,
    ToolAuthorizationError,
    ToolSessionError,
    is_denial,
    qualified_name,
)
from governor_core.types.json import JsonObject
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS
from governor_testkit.credentials import FakeCredentialIssuer, TokenClaims
from governor_testkit.gateway.jobs import JobProtocol, JobState
from governor_testkit.gateway.transport import WireTransport
from governor_testkit.stores import FakeCallLog

__all__ = [
    "AUTHORIZATION_FAILED",
    "UNKNOWN_RESOURCE",
    "FakeGateway",
    "FakeToolSession",
    "UnauthenticatedError",
]

# Any: Server is generic in its lifespan state, which the gateway never reads.
type McpServer = Server[Any] | MCPServer

UNKNOWN_RESOURCE = RpcErrorReply(http_status=400, code=-32602, message="unknown resource")
"""agentgateway's reply to a call the role policy refuses (decision record 0001)."""

AUTHORIZATION_FAILED = RpcErrorReply(http_status=403, message="authorization failed")
"""agentgateway's reply when the run binding refuses the token (decision record 0001)."""


DEFAULT_JOBS = JobProtocol()


class UnauthenticatedError(ToolSessionError):
    """The gateway did not accept the token (HTTP 401): unknown or expired."""


@dataclass(frozen=True, slots=True)
class _Mount:
    target: str
    server: McpServer
    run_id: str | None
    on_runs: bool = True


class FakeGateway:
    """Serves mounted MCP servers to sessions, under the policy model.

    ``issuer`` resolves token text to claims; without one, open sessions
    with :class:`TokenClaims`. ``call_log`` receives a record per call; one
    is created if none is given. ``clock`` decides token expiry and record
    times; it defaults to the issuer's clock, else the wall clock.
    """

    def __init__(
        self,
        policy: PolicyModel,
        *,
        issuer: FakeCredentialIssuer | None = None,
        call_log: FakeCallLog | None = None,
        jobs: JobProtocol = DEFAULT_JOBS,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.policy = policy
        self.call_log = call_log if call_log is not None else FakeCallLog()
        self._issuer = issuer
        self._jobs = jobs
        # Expiry must be judged on the clock the tokens were minted on.
        self._clock = clock or (issuer.now if issuer is not None else utc_now)
        self._mounts: dict[tuple[str, str | None], _Mount] = {}

    def mount(
        self, target: str, server: McpServer, *, run_id: str | None = None, on_runs: bool = True
    ) -> None:
        """Serve ``server`` as ``target``: for one run, or shared if ``run_id`` is ``None``.

        A shared target is also routed from every run's endpoint unless
        ``on_runs`` is false, when only the shared endpoint serves it.

        Mount a fresh server object per run: the server's state (its ledger,
        its jobs) belongs to the run, as with one container per run.
        """
        if not TARGET_PATTERN.fullmatch(target):
            raise ValueError(
                f"target {target!r} may hold only lowercase letters, digits, '-' and '.'"
            )
        key = (target, run_id)
        if key in self._mounts:
            raise ValueError(f"target {target!r} is already mounted for run {run_id!r}")
        self._mounts[key] = _Mount(target, server, run_id, on_runs)

    def unmount(self, target: str, *, run_id: str | None = None) -> None:
        self._mounts.pop((target, run_id), None)

    def _reachable(self, endpoint_run: str | None) -> dict[str, _Mount]:
        """The targets an endpoint routes to: shared ones, then the run's own."""
        found = {
            m.target: m
            for m in self._mounts.values()
            if m.run_id is None and (endpoint_run is None or m.on_runs)
        }
        if endpoint_run is not None:
            found |= {m.target: m for m in self._mounts.values() if m.run_id == endpoint_run}
        return found

    def _claims(self, token: SecretStr | str | TokenClaims) -> TokenClaims:
        if isinstance(token, TokenClaims):
            return token
        claims = self._issuer.claims(token) if self._issuer is not None else None
        if claims is None:
            raise UnauthenticatedError("HTTP 401: the gateway does not know this token")
        return claims

    @asynccontextmanager
    async def session(
        self,
        token: SecretStr | str | TokenClaims,
        *,
        endpoint: str | None = None,
        shared: bool = False,
    ) -> AsyncIterator[FakeToolSession]:
        """A ``ToolSession`` for ``token`` on the endpoint of run ``endpoint``.

        ``endpoint`` defaults to the token's own run, as a worker connects to
        its run's endpoint. Pass another run's id to test the run binding.
        With ``shared``, the session is on the shared endpoint, which only
        a catalog token (record 0018) or an engine role's token (plan 4.3)
        may use and which routes to the shared targets alone.
        """
        claims = self._claims(token)
        endpoint_run: str | None
        if shared:
            endpoint_run = None
            role = self.policy.roles.get(claims.role)
            bound = claims.role == CATALOG_ROLE or (
                role is not None and role.kind is RoleKind.ENGINE
            )
        else:
            endpoint_run = endpoint if endpoint is not None else claims.run_id
            bound = endpoint_run == claims.run_id
        try:
            async with AsyncExitStack() as stack:
                clients: dict[str, Client] = {}
                if bound:
                    for target, mount in self._reachable(endpoint_run).items():
                        client = Client(WireTransport(mount.server), mode="legacy", cache=None)
                        clients[target] = await stack.enter_async_context(client)
                yield FakeToolSession(self, claims, clients, bound=bound)
        except BaseExceptionGroup as group:
            # The SDK's task groups wrap an error raised in the session body;
            # give the caller the error itself, as a network session would.
            leaf = _only_leaf(group)
            if leaf is None:
                raise
            raise leaf from None

    # ----- used by sessions -------------------------------------------------

    def _now(self) -> datetime:
        return self._clock()

    def _record(
        self, claims: TokenClaims, tool: QualifiedTool, status: CallStatus, *, job_status: bool
    ) -> None:
        self.call_log.append(
            CallRecord(
                sub=claims.sub,
                jti=claims.jti,
                kind=CallKind.TOOL,
                status=status,
                occurred_at=self._clock(),
                tool=tool,
                job_status=job_status,
            )
        )


class FakeToolSession:
    """One token's session with the fake gateway. Satisfies ``ToolSession``."""

    def __init__(
        self,
        gateway: FakeGateway,
        claims: TokenClaims,
        clients: Mapping[str, Client],
        *,
        bound: bool,
    ) -> None:
        self._gateway = gateway
        self._claims = claims
        self._clients = dict(clients)
        self._bound = bound
        self.calls: list[ToolCall] = []
        """The calls made through :meth:`call_tool`, in order (job polls excluded)."""

    @property
    def claims(self) -> TokenClaims:
        return self._claims

    def _authenticate(self) -> None:
        if self._gateway._now() >= self._claims.expires_at:
            raise UnauthenticatedError("HTTP 401: the token has expired")

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        self._authenticate()
        if not self._bound:
            raise ToolSessionError(
                f"HTTP {AUTHORIZATION_FAILED.http_status} {AUTHORIZATION_FAILED.message}: "
                "the token is for another run"
            )
        policy, claims = self._gateway.policy, self._claims
        specs: list[ToolSpec] = []
        for target, client in sorted(self._clients.items()):
            cursor: str | None = None
            while True:
                listing = await client.list_tools(cursor=cursor)
                for tool in listing.tools:
                    name = QualifiedTool(target=target, tool=tool.name)
                    # The catalog role lists every served tool, as the compiled
                    # rule does (plan 6.6), not only the domain's catalog: so an
                    # unapproved tool shows up in the engine's comparison.
                    listed = (
                        claims.role == CATALOG_ROLE and name not in claims.deny
                    ) or policy.allows(claims.role, name, Action.LIST, claims.deny)
                    if listed:
                        specs.append(
                            ToolSpec(
                                name=str(name),
                                description=tool.description or "",
                                input_schema=tool.input_schema,
                                output_schema=tool.output_schema,
                            )
                        )
                cursor = listing.next_cursor
                if cursor is None:
                    break
        return tuple(specs)

    async def call_tool(self, call: ToolCall) -> ToolResult:
        tool = qualified_name(call.name)
        self.calls.append(call)
        # Marked by name, as the real gateway's access log is
        # (governor_gateway_agentgateway.call_record): a client polling over
        # HTTP sends each poll as a call of its own.
        result = await self._call(
            tool, call.arguments, job_status=tool.tool == self._gateway._jobs.status_tool
        )
        handle = self._gateway._jobs.handle(result)
        if handle is None:
            return result
        return await self._poll(tool, handle.job_id)

    async def _call(
        self, tool: QualifiedTool, arguments: JsonObject, *, job_status: bool
    ) -> ToolResult:
        self._authenticate()
        gateway, claims = self._gateway, self._claims
        if not self._bound:
            self._refuse(tool, AUTHORIZATION_FAILED, job_status=job_status)
        client = self._clients.get(tool.target)
        if client is None or not gateway.policy.allows(claims.role, tool, Action.CALL, claims.deny):
            self._refuse(tool, UNKNOWN_RESOURCE, job_status=job_status)
        try:
            raw = await client.call_tool(tool.tool, dict(arguments))
        except MCPError as exc:
            gateway._record(claims, tool, CallStatus.ERROR, job_status=job_status)
            _raise_for(RpcErrorReply(http_status=200, code=exc.code, message=exc.message), tool)
        gateway._record(claims, tool, CallStatus.OK, job_status=job_status)
        return _to_result(raw)

    def _refuse(self, tool: QualifiedTool, reply: RpcErrorReply, *, job_status: bool) -> NoReturn:
        self._gateway._record(self._claims, tool, CallStatus.DENIED, job_status=job_status)
        _raise_for(reply, tool)

    async def _poll(self, tool: QualifiedTool, job_id: str) -> ToolResult:
        jobs = self._gateway._jobs
        status_tool = QualifiedTool(target=tool.target, tool=jobs.status_tool)
        for _ in range(jobs.max_polls):
            await jobs.sleep(jobs.interval_seconds)
            polled = await self._call(status_tool, {"job_id": job_id}, job_status=True)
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
            text=f"job {job_id} ({tool}) did not finish after {jobs.max_polls} polls",
            is_error=True,
        )


def _only_leaf(group: BaseExceptionGroup[BaseException]) -> BaseException | None:
    """The one exception inside nested groups, or ``None`` if there are several."""
    leaves: list[BaseException] = []
    pending: list[BaseException] = [group]
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        else:
            leaves.append(current)
    return leaves[0] if len(leaves) == 1 else None


def _raise_for(reply: RpcErrorReply, tool: QualifiedTool) -> NoReturn:
    """Raise what a gateway adapter raises for an error reply."""
    if is_denial(reply, AGENTGATEWAY_DENIALS):
        raise ToolAuthorizationError(tool, reply.message or f"HTTP {reply.http_status}")
    raise ToolSessionError(
        f"{tool}: HTTP {reply.http_status}, JSON-RPC error {reply.code}: {reply.message}"
    )


def _to_result(raw: CallToolResult) -> ToolResult:
    """Translate an MCP tool result into the canonical type."""
    parts = [
        block.text if isinstance(block, TextContent) else f"[{block.type} content]"
        for block in raw.content
    ]
    structured = raw.structured_content
    return ToolResult(
        text="\n".join(parts),
        # The handshake-era protocol allows only objects here; anything else
        # stays in the text, which carries the same value as JSON.
        structured_content=structured if isinstance(structured, dict) else None,
        is_error=raw.is_error,
    )
