"""The access log's OTLP decoding and its mapping to call records.

The records below have the attributes agentgateway v1.8.1 exported for each
case when measured (decision record 0018): an allowed call, a role denial, a
job-status poll, a tool-call limit refusal (no MCP fields), a refused
foreign-run token, a bad token, an ``initialize`` and a model call.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs

from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallKind, CallStatus
from governor_gateway_agentgateway import (
    ACCESS_LOG_FIELDS,
    LLM_LISTENERS,
    AccessLogDecodeError,
    call_record,
    decode_export,
)
from governor_gateway_agentgateway.access_log import ACCESS_SCOPE

ROOT = Path(__file__).parents[4]
T0 = 1_798_426_402_000_000_000

TOKEN = {
    "jwt_sub": "run-a/phase-1",
    "jwt_jti": "dc00934230fd44dfb973a4b432a37ed8",
    "jwt_role": "r1",
    "jwt_run_id": "run-a",
}
MCP = {"listener": "mcp", "protocol": "mcp", "jwt.sub": "run-a/phase-1"}


def _record(offset_ms: int, attrs: Mapping[str, str | int]) -> LogRecord:
    values = [
        KeyValue(
            key=k,
            value=AnyValue(int_value=v) if isinstance(v, int) else AnyValue(string_value=v),
        )
        for k, v in attrs.items()
    ]
    return LogRecord(time_unix_nano=T0 + offset_ms * 1_000_000, attributes=values)


def _export(*records: LogRecord, scope: str = ACCESS_SCOPE) -> bytes:
    scope_logs = ScopeLogs(log_records=list(records))
    scope_logs.scope.name = scope
    return ExportLogsServiceRequest(
        resource_logs=[ResourceLogs(scope_logs=[scope_logs])]
    ).SerializeToString()


ALLOWED = {
    **MCP,
    **TOKEN,
    "http.response.status_code": "200",
    "mcp.method.name": "tools/call",
    "mcp_method": "tools/call",
    "mcp_tool": "t/a",
}
DENIED = {
    **ALLOWED,
    "http.response.status_code": "400",
    "mcp_tool": "t/b",
    "error": "mcp: authorization denied for tool: t_b",
    "reason": "Authorization",
}
JOB_STATUS = {**ALLOWED, "mcp_tool": "t/get_job_status"}
RATE_LIMITED = {
    "listener": "mcp",
    "protocol": "http",
    **TOKEN,
    "http.response.status_code": "200",
    "error": "mcp: rate limit exceeded",
    "reason": "RateLimit",
}
# Measured in a live run (plan 2.6): a tool name whose target does not exist.
UNROUTED = {
    **MCP,
    **TOKEN,
    "http.response.status_code": "500",
    "mcp.method.name": "tools/call",
    "mcp_method": "tools/call",
    "error": "mcp: failed to send message: invalid request: unknown service target",
    "reason": "MCP",
}
FOREIGN = {
    "listener": "mcp",
    "protocol": "http",
    **TOKEN,
    "jwt_run_id": "run-b",
    "http.response.status_code": "403",
    "error": "authorization failed",
    "reason": "Authorization",
}
BAD_TOKEN = {"listener": "mcp", "http.response.status_code": "401", "reason": "JwtAuth"}
INITIALIZE = {**MCP, **TOKEN, "http.response.status_code": 200, "mcp_method": "initialize"}
MODEL = {"listener": "llm", "http.response.status_code": "200", "gen_ai.request.model": "x"}


def test_decodes_each_record_with_the_fields_read() -> None:
    entries = decode_export(_export(_record(5, DENIED), _record(1, ALLOWED)))
    assert [e.tool for e in entries] == ["t/a", "t/b"]  # oldest first
    first = entries[0]
    assert first.occurred_at == datetime.fromtimestamp((T0 + 1_000_000) / 1e9, tz=UTC)
    assert (first.listener, first.status_code, first.sub, first.jti, first.role, first.run_id) == (
        "mcp",
        200,
        "run-a/phase-1",
        TOKEN["jwt_jti"],
        "r1",
        "run-a",
    )
    assert entries[1].reason == "Authorization"


def test_an_allowed_call_is_an_ok_tool_record() -> None:
    (entry,) = decode_export(_export(_record(0, ALLOWED)))
    record = call_record(entry)
    assert record is not None
    assert record.kind is CallKind.TOOL
    assert record.status is CallStatus.OK
    assert record.tool == QualifiedTool(target="t", tool="a")
    assert (record.sub, record.jti, record.job_status) == ("run-a/phase-1", TOKEN["jwt_jti"], False)


def test_a_role_denial_is_denied() -> None:
    (entry,) = decode_export(_export(_record(0, DENIED)))
    record = call_record(entry)
    assert record is not None and record.status is CallStatus.DENIED


def test_a_job_status_poll_is_marked() -> None:
    (entry,) = decode_export(_export(_record(0, JOB_STATUS)))
    record = call_record(entry)
    assert record is not None and record.job_status


def test_a_failed_call_is_an_error() -> None:
    (entry,) = decode_export(_export(_record(0, {**ALLOWED, "http.response.status_code": "500"})))
    record = call_record(entry)
    assert record is not None and record.status is CallStatus.ERROR


def test_a_tool_call_limit_refusal_is_limited_and_names_no_tool() -> None:
    (entry,) = decode_export(_export(_record(0, RATE_LIMITED)))
    record = call_record(entry)
    assert record is not None
    assert (record.status, record.tool, record.sub) == (CallStatus.LIMITED, None, "run-a/phase-1")
    assert not record.job_status


def test_a_call_no_target_serves_is_unrouted_and_names_no_tool() -> None:
    (entry,) = decode_export(_export(_record(0, UNROUTED)))
    record = call_record(entry)
    assert record is not None
    assert (record.status, record.tool, record.sub) == (CallStatus.UNROUTED, None, "run-a/phase-1")
    assert not record.job_status


@pytest.mark.parametrize(
    "attrs",
    [
        FOREIGN,
        BAD_TOKEN,
        INITIALIZE,
        MODEL,
        {**ALLOWED, "mcp_tool": "no-slash"},
        {key: value for key, value in RATE_LIMITED.items() if key != "jwt_sub"},
        {key: value for key, value in UNROUTED.items() if key != "jwt_jti"},
    ],
    ids=[
        "foreign-run",
        "bad-token",
        "initialize",
        "model",
        "unqualified",
        "rate-limited-without-sub",
        "unrouted-without-jti",
    ],
)
def test_other_requests_are_not_calls(attrs: Mapping[str, str | int]) -> None:
    (entry,) = decode_export(_export(_record(0, attrs)))
    assert call_record(entry) is None


# The LLM listener's records (plan 3.3), with the attributes the deployed
# configuration adds, as agentgateway v1.8.1 logged them when measured.
LLM: dict[str, str | int] = {"listener": "llm", **TOKEN}
MODEL_OK: dict[str, str | int] = {
    **LLM,
    "http.response.status_code": "200",
    "llm_model": "claude-haiku-5-5",
    "llm_input_tokens": 150_000,
    "llm_cache_read_tokens": 40_000,
    "llm_cache_write_tokens": 10_000,
    "llm_output_tokens": 1000,
    "llm_cost_usd": "0.0775",
}


@pytest.mark.parametrize("listener", ["decisions", "memory-decisions"])
def test_a_call_on_a_decision_listener_is_a_model_record(listener: str) -> None:
    """Measured on v1.8.1 (plan 6.4): a request on the decisions listener is logged
    with ``listener: decisions``; memory-service's (plan 5.6) is read the same way."""
    decision = {**MODEL_OK, "listener": listener, "llm_model": "jev-1.16.0"}
    (entry,) = decode_export(_export(_record(0, decision)))
    record = call_record(entry)
    assert record is not None
    assert (record.kind, record.model) == (CallKind.MODEL, "jev-1.16.0")


def test_a_model_call_is_a_model_record_with_the_gateways_usage_and_cost() -> None:
    (entry,) = decode_export(_export(_record(0, MODEL_OK)))
    record = call_record(entry)
    assert record is not None
    assert (record.kind, record.status, record.model, record.role) == (
        CallKind.MODEL,
        CallStatus.OK,
        "claude-haiku-5-5",
        "r1",
    )
    assert str(record.cost.usd) == "0.0775"
    usage = record.cost.usage
    # llm.inputTokens counts the cache too; the core's buckets are disjoint.
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (
        100_000,
        40_000,
        10_000,
    )
    assert usage.output_tokens == 1000


@pytest.mark.parametrize(
    ("attrs", "status"),
    [
        ({**LLM, "http.response.status_code": "403", "reason": "Authorization"}, CallStatus.DENIED),
        ({**LLM, "http.response.status_code": "429", "reason": "RateLimit"}, CallStatus.LIMITED),
        (
            {**LLM, "http.response.status_code": "429", "llm_model": "claude-haiku-5-5"},
            CallStatus.ERROR,
        ),
        (
            {**LLM, "http.response.status_code": "503", "reason": "UpstreamFailure"},
            CallStatus.ERROR,
        ),
    ],
    ids=["models-claim", "model-call-limit", "provider-429", "upstream-down"],
)
def test_a_refused_or_failed_model_call_is_recorded_at_no_cost(
    attrs: Mapping[str, str | int], status: CallStatus
) -> None:
    (entry,) = decode_export(_export(_record(0, attrs)))
    record = call_record(entry)
    assert record is not None
    assert (record.kind, record.status) == (CallKind.MODEL, status)
    assert record.cost.usd == 0
    assert record.tool is None


def test_an_llm_request_that_routed_no_model_and_succeeded_is_not_a_call() -> None:
    (entry,) = decode_export(_export(_record(0, {**LLM, "http.response.status_code": "200"})))
    assert call_record(entry) is None


def test_other_scopes_are_skipped() -> None:
    assert decode_export(_export(_record(0, ALLOWED), scope="something.else")) == ()


def test_a_body_that_is_not_an_export_is_refused() -> None:
    with pytest.raises(AccessLogDecodeError):
        decode_export(b"\xff\xff\xff not protobuf")


def test_the_deployed_config_adds_every_field_the_decoder_reads() -> None:
    config = yaml.safe_load((ROOT / "infra/agentgateway/config.yaml").read_text("utf-8"))
    assert config["frontendPolicies"]["accessLog"]["add"] == ACCESS_LOG_FIELDS


def test_every_listener_serving_the_llm_routes_is_read_for_model_calls() -> None:
    """The decision listeners (plans 6.4 and 5.6) serve the same routes as the
    worker's, so guard-service's and memory-service's calls on them are model calls
    in the call log, not dropped."""
    config = yaml.safe_load((ROOT / "infra/agentgateway/config.yaml").read_text("utf-8"))
    assert set(config["llm"]["gateways"]) == LLM_LISTENERS
