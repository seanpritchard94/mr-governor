"""``POST /v1/logs``: the gateway's streamed access log feeds the engine's call log (plan 2.3).

Through the engine's real composition root: the settings name the key file,
the wiring builds the receiver over the selected call log, and the run API
serves it.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx2
import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs

from governor_core.composition import Resolver
from governor_core.errors import ConfigurationError
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallStatus, InMemoryCallLog
from governor_core.ports.launcher import ImageRef
from governor_engine.api import MAX_EXPORT_BYTES
from governor_engine.settings import EngineSettings
from governor_engine.wiring import Registries, access_log_receiver, wire
from governor_example.catalog import listing_server
from governor_testkit.catalog import approve_kits, write_catalog
from governor_testkit.stores import FakeCallLog

KEY = "0123abcd" * 8
SUB = "run-1/phase-2"
PROTOBUF = {"content-type": "application/x-protobuf"}

NOTES = ImageRef(repository="mr-governor/example", digest="sha256:" + "0" * 64)
NOTES_CATALOG = approve_kits({"library": (listing_server(), NOTES)}).catalog
"""The example domain's catalog, approved from its server's offline listing."""


def _export(*calls: tuple[str, str, str]) -> bytes:
    """One OTLP export with a ``tools/call`` record per ``(tool, status, reason)``."""
    records = []
    for i, (tool, status, reason) in enumerate(calls):
        attrs = {
            "listener": "mcp",
            "http.response.status_code": status,
            "jwt_sub": SUB,
            "jwt_jti": f"jti-{i}",
            "mcp_method": "tools/call",
            "mcp_tool": tool,
        }
        if reason:
            attrs["reason"] = reason
        records.append(
            LogRecord(
                time_unix_nano=1_798_426_402_000_000_000 + i,
                attributes=[
                    KeyValue(key=k, value=AnyValue(string_value=v)) for k, v in attrs.items()
                ],
            )
        )
    scope = ScopeLogs(log_records=records)
    scope.scope.name = "agentgateway.access"
    return ExportLogsServiceRequest(
        resource_logs=[ResourceLogs(scope_logs=[scope])]
    ).SerializeToString()


def _service(tmp_path: Path, log: InMemoryCallLog) -> httpx2.AsyncClient:
    key_file = tmp_path / "access-log.key"
    key_file.write_text(KEY + "\n")
    registries = Registries()
    registries.call_log.register("test", lambda options: log)
    settings = EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "tool_catalog": write_catalog(tmp_path / "catalog.json", NOTES_CATALOG),
            "call_log": {"adapter": "test"},
            "access_log_key_file": str(key_file),
            "operator_key_file": str(key_file),  # any key: these tests send none
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
        }
    )
    service = wire(settings, Resolver(), registries)
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=service.app), base_url="https://engine.invalid"
    )


def test_the_gateways_tool_calls_reach_the_call_log(tmp_path: Path) -> None:
    log = InMemoryCallLog()

    async def scenario() -> None:
        async with _service(tmp_path, log) as client:
            body = _export(
                ("notes/add_note", "200", ""),
                ("notes/seed", "400", "Authorization"),
                ("notes/get_job_status", "200", ""),
            )
            reply = await client.post(
                "/v1/logs", content=body, headers={**PROTOBUF, "Authorization": f"Bearer {KEY}"}
            )
            assert reply.status_code == 200, reply.text
            assert reply.headers["content-type"] == "application/x-protobuf"
            assert reply.content == b""

    asyncio.run(scenario())
    records = asyncio.run(log.records(SUB))
    assert [(r.tool, r.status, r.job_status) for r in records] == [
        (QualifiedTool.parse("notes/add_note"), CallStatus.OK, False),
        (QualifiedTool.parse("notes/seed"), CallStatus.DENIED, False),
        (QualifiedTool.parse("notes/get_job_status"), CallStatus.OK, True),
    ]


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({**PROTOBUF}, 401),
        ({**PROTOBUF, "Authorization": "Bearer wrong"}, 401),
        ({**PROTOBUF, "Authorization": f"Basic {KEY}"}, 401),
        ({"content-type": "application/json", "Authorization": f"Bearer {KEY}"}, 415),
    ],
    ids=["no-key", "wrong-key", "not-bearer", "json"],
)
def test_an_export_without_the_key_or_in_another_encoding_is_refused(
    tmp_path: Path, headers: dict[str, str], status: int, caplog: pytest.LogCaptureFixture
) -> None:
    log = InMemoryCallLog()
    caplog.set_level(logging.WARNING, logger="governor_engine.api")

    async def scenario() -> None:
        async with _service(tmp_path, log) as client:
            reply = await client.post(
                "/v1/logs", content=_export(("notes/add_note", "200", "")), headers=headers
            )
            assert reply.status_code == status
            assert KEY not in reply.text

    asyncio.run(scenario())
    assert asyncio.run(log.records(SUB)) == ()
    # A refused export is gateway record the call log never sees: never silent.
    assert any("Refused an access-log export" in r.message for r in caplog.records)
    assert all(KEY not in r.getMessage() for r in caplog.records)


def test_a_body_that_is_no_export_or_too_large_is_refused(tmp_path: Path) -> None:
    log = InMemoryCallLog()
    auth = {**PROTOBUF, "Authorization": f"Bearer {KEY}"}

    async def scenario() -> None:
        async with _service(tmp_path, log) as client:
            bad = await client.post("/v1/logs", content=b"\xff\xff not protobuf", headers=auth)
            assert bad.status_code == 400
            big = await client.post(
                "/v1/logs", content=b"\0" * (MAX_EXPORT_BYTES + 1), headers=auth
            )
            assert big.status_code == 413

    asyncio.run(scenario())
    assert asyncio.run(log.records(SUB)) == ()


def test_without_a_key_file_the_endpoint_is_not_served(tmp_path: Path) -> None:
    registries = Registries()
    (tmp_path / "operator.key").write_text("operator-test-key\n")
    settings = EngineSettings.model_validate(
        {
            "domain": {"adapter": "example"},
            "worker_url": "https://worker.invalid",
            "tool_catalog": write_catalog(tmp_path / "catalog.json", NOTES_CATALOG),
            "operator_key_file": str(tmp_path / "operator.key"),
            # G6 (plan 6.5): a domain needs its output guard; never called here.
            "output_guard": {
                "adapter": "guard-service",
                "options": {"url": "https://guard-service.invalid:8443"},
            },
        }
    )
    service = wire(settings, Resolver(), registries)

    async def scenario() -> None:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=service.app), base_url="https://engine.invalid"
        ) as client:
            reply = await client.post("/v1/logs", content=b"", headers=PROTOBUF)
            assert reply.status_code == 404

    asyncio.run(scenario())


def test_a_missing_or_empty_key_or_a_read_only_call_log_fails_at_start(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot read"):
        access_log_receiver(str(tmp_path / "missing.key"), InMemoryCallLog())
    empty = tmp_path / "empty.key"
    empty.write_text("\n")
    with pytest.raises(ConfigurationError, match="empty"):
        access_log_receiver(str(empty), InMemoryCallLog())

    class ReadOnly:
        async def records(self, sub: str) -> tuple[()]:
            return ()

    keyed = tmp_path / "k.key"
    keyed.write_text(KEY)
    with pytest.raises(ConfigurationError, match="accepts appends"):
        access_log_receiver(str(keyed), ReadOnly())
    assert access_log_receiver(str(keyed), FakeCallLog()).key.get_secret_value() == KEY


def _model_export(attrs: dict[str, str]) -> bytes:
    record = LogRecord(
        time_unix_nano=1_798_426_402_000_000_000,
        attributes=[KeyValue(key=k, value=AnyValue(string_value=v)) for k, v in attrs.items()],
    )
    scope = ScopeLogs(log_records=[record])
    scope.scope.name = "agentgateway.access"
    return ExportLogsServiceRequest(
        resource_logs=[ResourceLogs(scope_logs=[scope])]
    ).SerializeToString()


@pytest.mark.parametrize(("cost", "warned"), [("0.0001", False), (None, True)])
def test_a_model_call_the_gateway_did_not_price_is_recorded_and_flagged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, cost: str | None, warned: bool
) -> None:
    """Plan 3.3: the gateway's cost is the cost of record; a call it could not
    price is kept at $0 and the engine says so, rather than losing it quietly."""
    log = InMemoryCallLog()
    attrs = {
        "listener": "llm",
        "http.response.status_code": "200",
        "jwt_sub": SUB,
        "jwt_jti": "jti-m",
        "llm_model": "claude-haiku-5-5",
    }
    if cost is not None:
        attrs["llm_cost_usd"] = cost

    async def scenario() -> None:
        async with _service(tmp_path, log) as client:
            reply = await client.post(
                "/v1/logs",
                content=_model_export(attrs),
                headers={**PROTOBUF, "Authorization": f"Bearer {KEY}"},
            )
            assert reply.status_code == 200, reply.text

    with caplog.at_level(logging.WARNING, logger="governor_engine"):
        asyncio.run(scenario())
    (record,) = asyncio.run(log.records(SUB))
    assert (record.model, record.status) == ("claude-haiku-5-5", CallStatus.OK)
    assert ("no cost for a claude-haiku-5-5 call" in caplog.text) is warned
