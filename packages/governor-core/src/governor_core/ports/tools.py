"""The ``ToolSession`` port: list and call tools over MCP, through the gateway.

**Names.** Across this port, tool names are qualified, ``target/tool``, the
form roles, the lifecycle and the policy model use (architecture 7.2).
:class:`~governor_core.types.tools.ToolSpec` and
:class:`~governor_core.types.tools.ToolCall` keep ``name`` a plain string,
because a model-issued call may name anything and must still be
representable; a session parses it with :meth:`QualifiedTool.parse` and
refuses a name that is not qualified. The gateway adapter maps qualified
names to the gateway's wire form (agentgateway's ``<target>_<tool>``,
decision record 0001) and back.

**Denials.** A session raises :class:`ToolAuthorizationError` when the gateway
refuses a call by policy. A tool's own failure is not an exception: it is a
:class:`~governor_core.types.tools.ToolResult` with ``is_error``. The worker
turns a denial into an error tool result for the model; the engine's tool
facade (:mod:`governor_core.engine_tools`) records it and fails the run.

How a denial looks on the wire is gateway-specific, so it stays out of the
error type. An adapter classifies a JSON-RPC error reply with
:func:`is_denial` against a table of :class:`DenialSignature`, such as
:data:`AGENTGATEWAY_DENIALS`.

**Jobs.** A session polls job-status tools itself, so polling costs no model
turn and never counts against the tool-call budget (architecture 7.1).
Tool calls are never retried automatically.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from governor_core.fail_mode import FailMode
from governor_core.policy.names import QualifiedTool
from governor_core.registry import Port
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec

__all__ = [
    "AGENTGATEWAY_DENIALS",
    "TOOL_SESSION_PORT",
    "DenialSignature",
    "RpcErrorReply",
    "StubToolSession",
    "ToolAuthorizationError",
    "ToolNameError",
    "ToolSession",
    "ToolSessionError",
    "is_denial",
    "qualified_name",
]


class ToolSessionError(Exception):
    """The session could not complete a request (transport, protocol, gateway)."""


class ToolNameError(ToolSessionError, ValueError):
    """A call named a tool that is not a qualified ``target/tool`` name."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"tool name {name!r} is not a qualified 'target/tool' name")


class ToolAuthorizationError(ToolSessionError):
    """The gateway refused the call by policy: the token's role does not grant it.

    ``detail`` is the gateway's message, for logs only; match on the class.
    """

    def __init__(self, tool: QualifiedTool, detail: str = "") -> None:
        self.tool = tool
        self.detail = detail
        suffix = f": {detail}" if detail else ""
        super().__init__(f"the gateway denied {tool}{suffix}")


def qualified_name(name: str) -> QualifiedTool:
    """Parse a qualified tool name, raising :class:`ToolNameError` if it is not one."""
    try:
        return QualifiedTool.parse(name)
    except ValidationError as exc:
        raise ToolNameError(name) from exc


@runtime_checkable
class ToolSession(Protocol):
    """One caller's view of the gateway, under one token."""

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        """The tools this token may see, with qualified names."""
        ...

    async def call_tool(self, call: ToolCall) -> ToolResult:
        """Call one tool. Raises :class:`ToolAuthorizationError` on a denial."""
        ...


# ----- Classifying denials (for adapters) ------------------------------------


@dataclass(frozen=True, slots=True)
class RpcErrorReply:
    """An error reply to ``tools/call``, as an adapter saw it on the wire."""

    http_status: int
    code: int | None = None
    """The JSON-RPC error code, if the body carried one."""
    message: str = ""


@dataclass(frozen=True, slots=True)
class DenialSignature:
    """One shape of reply that means "denied by policy". ``None`` matches anything."""

    http_status: int | None = None
    code: int | None = None
    message: str | None = None
    """Compared case-insensitively, after stripping whitespace."""

    def matches(self, reply: RpcErrorReply) -> bool:
        if self.http_status is not None and reply.http_status != self.http_status:
            return False
        if self.code is not None and reply.code != self.code:
            return False
        if self.message is not None:
            return reply.message.strip().casefold() == self.message.strip().casefold()
        return True


AGENTGATEWAY_DENIALS: tuple[DenialSignature, ...] = (
    DenialSignature(code=-32602, message="unknown resource"),
    DenialSignature(http_status=403),
)
"""agentgateway v1.8.1's denials (decision record 0001).

A role or ``deny`` overlay denial is JSON-RPC ``-32602 "unknown resource"``
(sent with HTTP 400). ``-32602`` alone is not a denial: it also means invalid
parameters, from the gateway or a tool server. HTTP 403 means the run binding
refused the token (another run's endpoint), which is an authorization failure
too. This table is wire knowledge for the gateway's ``ToolSession`` adapter
(1.5), kept here only until that adapter exists; the core's error type does
not depend on it.
"""


def is_denial(reply: RpcErrorReply, signatures: Iterable[DenialSignature]) -> bool:
    """Whether ``reply`` matches any of the gateway's denial signatures."""
    return any(signature.matches(reply) for signature in signatures)


# ----- Stub -------------------------------------------------------------------


class StubToolSession:
    """Serves canned results. A tool with no result is denied, as at the gateway.

    The testkit's fake gateway (plan 0.6) enforces the real policy model;
    this stub only gives the port an implementation in the core.
    """

    def __init__(
        self,
        results: Mapping[str, ToolResult],
        *,
        specs: Iterable[ToolSpec] | None = None,
    ) -> None:
        self._results = {qualified_name(name): result for name, result in results.items()}
        self._specs = (
            tuple(specs)
            if specs is not None
            else tuple(ToolSpec(name=str(name)) for name in self._results)
        )
        self.calls: list[ToolCall] = []

    async def list_tools(self) -> tuple[ToolSpec, ...]:
        return self._specs

    async def call_tool(self, call: ToolCall) -> ToolResult:
        tool = qualified_name(call.name)
        self.calls.append(call)
        result = self._results.get(tool)
        if result is None:
            raise ToolAuthorizationError(tool, "unknown resource")
        return result


TOOL_SESSION_PORT = Port[ToolSession](name="tool_session", fail_mode=FailMode.CLOSED)
"""Authorization lives behind this port, so it has no "off" mode."""
