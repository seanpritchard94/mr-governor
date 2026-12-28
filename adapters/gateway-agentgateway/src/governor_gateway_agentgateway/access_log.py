"""agentgateway's access log, as it streams to the engine (plan 2.3, decision record 0018).

The gateway writes one access-log record per request. The deployed
configuration (``infra/agentgateway/config.yaml``) adds the token's claims to
each record with CEL (:data:`ACCESS_LOG_FIELDS`) and exports the records over
OTLP/HTTP to the engine (``POST /v1/logs``), which is how the gateway's own
record of every tool call reaches the control plane.

This module turns one OTLP export into typed values and nothing else:

- :func:`decode_export` parses the protobuf body into
  :class:`AccessLogEntry` values, one per record of the gateway's access
  scope (``agentgateway.access``); records of any other scope are skipped.
- :func:`call_record` maps an entry to the core's
  :class:`~governor_core.ports.call_log.CallRecord`: only an MCP
  ``tools/call`` with a token's ``sub`` and ``jti`` and a qualified tool is a
  call. A policy denial (``reason: Authorization``) is ``denied``, any other
  status outside 2xx, or a tool error the gateway marks ``error``, is
  ``error``. A tool-call limit refusal on the MCP listener is ``limited``,
  and a ``tools/call`` logged without a tool is ``unrouted``.

Measured on v1.8.1 (record 0018): a call refused by a tool-call limit is
logged with ``reason: RateLimit`` but without the MCP fields (no method, no
tool). It never reached a tool, and the visit's budget was spent already, so
it is a ``limited`` record that names no tool (from plan 2.4): budgets skip
it, and the audit uses it to explain a worker's report of a refused call.

Measured on v1.8.1 in a live run (plan 2.6): a call naming a target that
does not exist (``target_eval_report``) gets HTTP 500 ``unknown service
target`` and is logged with the method, ``reason: MCP`` and no tool. It is
an ``unrouted`` record: budgets count it, and the audit uses it to explain
the worker's report of the failed call. Before, it was dropped, and the
audit flagged the worker's report as invented.

No vendor type leaves this module: the protobuf classes stay inside.
"""

from __future__ import annotations

from datetime import UTC, datetime

from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue
from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallKind, CallRecord, CallStatus
from governor_mcp_kit.protocol import JOB_STATUS_TOOL

__all__ = [
    "ACCESS_LOG_FIELDS",
    "ACCESS_SCOPE",
    "AccessLogDecodeError",
    "AccessLogEntry",
    "call_record",
    "decode_export",
]

ACCESS_SCOPE = "agentgateway.access"
"""The instrumentation scope of the gateway's access-log records."""

ACCESS_LOG_FIELDS: dict[str, str] = {
    "jwt_sub": "jwt.sub",
    "jwt_jti": "jwt.jti",
    "jwt_role": "jwt.role",
    "jwt_run_id": "jwt.run_id",
    "mcp_method": "mcp.methodName",
    "mcp_tool": 'mcp.tool.target + "/" + mcp.tool.name',
}
"""The fields the deployed configuration adds to every record (``accessLog.add``).

A field whose expression fails (no token, no MCP tool) is left out of the
record, so each is optional here.
"""

_TOOLS_CALL = "tools/call"
_DENIED_REASONS = frozenset({"Authorization"})
_LIMITED_REASON = "RateLimit"
_MCP_LISTENER = "mcp"


class AccessLogDecodeError(ValueError):
    """The body is not an OTLP logs export."""


class AccessLogEntry(BaseModel):
    """One request as the gateway logged it, with the fields mr-governor reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurred_at: AwareDatetime
    listener: str | None = None
    status_code: int | None = None
    sub: str | None = None
    jti: str | None = None
    role: str | None = None
    run_id: str | None = None
    method: str | None = None
    tool: str | None = None
    """``target/tool`` as the gateway logged it; parsed by :func:`call_record`."""
    reason: str | None = None
    """Why the gateway refused or failed the request (``Authorization``, ``RateLimit``, ``JwtAuth``)."""
    error: str | None = None


def decode_export(body: bytes) -> tuple[AccessLogEntry, ...]:
    """The access-log entries in one OTLP/HTTP protobuf export, oldest first."""
    request = ExportLogsServiceRequest()
    try:
        request.ParseFromString(body)
    except DecodeError as exc:
        raise AccessLogDecodeError(f"not an OTLP logs export: {exc}") from exc
    entries: list[AccessLogEntry] = []
    for resource_logs in request.resource_logs:
        for scope_logs in resource_logs.scope_logs:
            if scope_logs.scope.name != ACCESS_SCOPE:
                continue
            for record in scope_logs.log_records:
                attrs = {a.key: _scalar(a.value) for a in record.attributes}
                nanos = record.time_unix_nano or record.observed_time_unix_nano
                try:
                    entries.append(
                        AccessLogEntry(
                            occurred_at=datetime.fromtimestamp(nanos / 1e9, tz=UTC),
                            listener=_text(attrs.get("listener")),
                            status_code=_int(attrs.get("http.response.status_code")),
                            sub=_text(attrs.get("jwt_sub")),
                            jti=_text(attrs.get("jwt_jti")),
                            role=_text(attrs.get("jwt_role")),
                            run_id=_text(attrs.get("jwt_run_id")),
                            method=_text(attrs.get("mcp_method")),
                            tool=_text(attrs.get("mcp_tool")),
                            reason=_text(attrs.get("reason")),
                            error=_text(attrs.get("error")),
                        )
                    )
                except ValidationError as exc:
                    raise AccessLogDecodeError(f"an access-log record is malformed: {exc}") from exc
    entries.sort(key=lambda e: e.occurred_at)
    return tuple(entries)


def call_record(entry: AccessLogEntry) -> CallRecord | None:
    """The tool call ``entry`` records, or ``None`` when it records none.

    Not a call: any method but ``tools/call`` (``initialize``, ``tools/list``)
    and a request without a token's ``sub`` and ``jti`` (refused before
    authentication). A tool-call limit refusal on the MCP listener is a
    ``limited`` record, and a ``tools/call`` logged without a tool (no target
    serves the name) an ``unrouted`` one; neither names a tool (see the module
    notes).
    """
    if not entry.sub or not entry.jti:
        return None
    if (
        entry.reason == _LIMITED_REASON
        and entry.listener == _MCP_LISTENER
        and entry.method is None
        and entry.tool is None
    ):
        return CallRecord(
            sub=entry.sub,
            jti=entry.jti,
            kind=CallKind.TOOL,
            status=CallStatus.LIMITED,
            occurred_at=entry.occurred_at,
        )
    if entry.method != _TOOLS_CALL:
        return None
    if not entry.tool:
        # A call the gateway could route to no target (an unknown target in
        # the tool's name): it logs the method but no tool (plan 2.6, live).
        # Kept, so the audit can explain the worker's report of it.
        return CallRecord(
            sub=entry.sub,
            jti=entry.jti,
            kind=CallKind.TOOL,
            status=CallStatus.UNROUTED,
            occurred_at=entry.occurred_at,
        )
    try:
        tool = QualifiedTool.parse(entry.tool)
    except ValueError:
        return None
    if entry.reason in _DENIED_REASONS:
        status = CallStatus.DENIED
    elif (
        entry.reason is not None or entry.status_code is None or not 200 <= entry.status_code < 300
    ):
        status = CallStatus.ERROR
    else:
        status = CallStatus.OK
    return CallRecord(
        sub=entry.sub,
        jti=entry.jti,
        kind=CallKind.TOOL,
        status=status,
        occurred_at=entry.occurred_at,
        tool=tool,
        job_status=tool.tool == JOB_STATUS_TOOL,
    )


type _Scalar = str | int | float | bool | None


def _scalar(value: AnyValue) -> _Scalar:
    kind = value.WhichOneof("value")
    if kind == "string_value":
        return value.string_value
    if kind == "int_value":
        return value.int_value
    if kind == "double_value":
        return value.double_value
    if kind == "bool_value":
        return value.bool_value
    return None  # arrays, maps and bytes: no field mr-governor reads has one


def _text(value: _Scalar) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value)
    return text or None


def _int(value: _Scalar) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except ValueError:
        return None
