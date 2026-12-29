"""The MCP guardrail hook: G2 on arguments, G4 on risky calls, G1 then G2 on results; and its gRPC server."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, Protocol

import grpc
import pytest
from google.protobuf import struct_pb2

from governor_core.ports.guard import Allow, GuardInput, GuardPoint, Redact, Verdict
from governor_guard_service._proto import ext_mcp_pb2 as pb
from governor_guard_service.mcp_hook import EXT_MCP_SERVICE
from governor_guard_service.server import grpc_server
from governor_guard_service.settings import TlsSettings
from governor_guard_service.wiring import GuardServiceRuntime

SUB = "run-1/phase-0"
CERTS = Path(__file__).parents[4] / "infra" / "certs" / "generate.sh"

# Any: JSON-RPC params and results, built and read field by field.
type Json = Any
type Factory = Callable[..., GuardServiceRuntime]


class Guarded(Protocol):
    BLOCK: str
    SECRET: str
    MASK: str
    seen: list[GuardInput]


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def metadata(
    sub: str | None = SUB, risky: bool | str | None = False, qualified: str | float | None = None
) -> struct_pb2.Struct:
    context = struct_pb2.Struct()
    if sub is not None:
        context.update({"sub": sub})
    if risky is not None:
        context.update({"risky": risky})
    if qualified is not None:
        context.update({"tool": qualified})
    return context


def call_request(
    tool: str = "lookup", arguments: Json = None, *, method: str = "tools/call", **meta: Any
) -> pb.McpRequest:
    params = {"name": tool, "arguments": arguments if arguments is not None else {}}
    return pb.McpRequest(
        service_names=["ds-tools"],
        method=method,
        metadata_context=metadata(**meta),
        mcp_request=json.dumps(params).encode(),
    )


def call_response(result: Json, *, method: str = "tools/call") -> pb.McpResponse:
    return pb.McpResponse(
        service_names=["ds-tools"],
        method=method,
        metadata_context=metadata(),
        mcp_response=json.dumps(result).encode(),
    )


def outcome(result: pb.McpRequestResult | pb.McpResponseResult) -> str | None:
    arm: str | None = result.WhichOneof("result")
    return arm


def test_a_clean_call_passes_and_its_strings_are_screened_at_g2(
    guard: Guarded, make_service: Factory
) -> None:
    hook = make_service(guard).hook
    result = run(hook.check_request(call_request(arguments={"q": "hi", "n": 3, "tags": ["a"]})))
    assert outcome(result) == "pass"
    assert sorted((i.point, i.content) for i in guard.seen) == [
        (GuardPoint.LLM_REQUEST, "a"),
        (GuardPoint.LLM_REQUEST, "hi"),
    ]
    assert {i.sub for i in guard.seen} == {SUB}


def test_a_secret_in_an_argument_is_redacted_in_place(
    guard: Guarded, make_service: Factory
) -> None:
    hook = make_service(guard).hook
    arguments = {"note": f"key {guard.SECRET}", "nested": [{"x": guard.SECRET}], "n": 1}
    result = run(hook.check_request(call_request(arguments=arguments)))
    assert outcome(result) == "mutated"
    params = json.loads(result.mutated)
    assert params == {
        "name": "lookup",
        "arguments": {"note": f"key {guard.MASK}", "nested": [{"x": guard.MASK}], "n": 1},
    }


def test_a_blocked_argument_refuses_the_call(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    result = run(hook.check_request(call_request(arguments={"q": guard.BLOCK})))
    assert outcome(result) == "error"
    assert result.error.code == pb.AuthorizationError.PERMISSION_DENIED
    assert "g2" in result.error.reason


@pytest.mark.parametrize("risky", [True, None, "yes"], ids=["flagged", "missing", "not-a-bool"])
def test_a_risky_call_is_screened_at_g4(
    guard: Guarded, make_service: Factory, risky: bool | str | None
) -> None:
    hook = make_service(guard).hook
    run(hook.check_request(call_request("drop_table", {"table": "t"}, risky=risky)))
    g4 = [i.content for i in guard.seen if i.point is GuardPoint.TOOL_AUTHORIZATION]
    assert [json.loads(c) for c in g4] == [{"tool": "drop_table", "arguments": {"table": "t"}}]


def test_g4_screens_the_qualified_name_the_gateway_sends(
    guard: Guarded, make_service: Factory
) -> None:
    """The compiled ``tool`` metadata (plan 6.7) names the target, as the
    domain's marks and G4's calibration set do; the params' name has lost it."""
    hook = make_service(guard).hook
    request = call_request(
        "fetch", {"url": "https://a.example"}, risky=True, qualified="fetch/fetch"
    )
    run(hook.check_request(request))
    g4 = [i.content for i in guard.seen if i.point is GuardPoint.TOOL_AUTHORIZATION]
    assert [json.loads(c)["tool"] for c in g4] == ["fetch/fetch"]


@pytest.mark.parametrize("tool", ["", 3.0], ids=["empty", "not-a-string"])
def test_g4_falls_back_to_the_params_name_without_a_usable_tool_key(
    guard: Guarded, make_service: Factory, tool: str | float
) -> None:
    hook = make_service(guard).hook
    run(hook.check_request(call_request("fetch", {}, risky=True, qualified=tool)))
    g4 = [i.content for i in guard.seen if i.point is GuardPoint.TOOL_AUTHORIZATION]
    assert [json.loads(c)["tool"] for c in g4] == ["fetch"]


def test_a_risky_call_the_guard_blocks_is_refused(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard, points=(GuardPoint.LLM_REQUEST, GuardPoint.TOOL_AUTHORIZATION)).hook
    result = run(hook.check_request(call_request(guard.BLOCK, {}, risky=True)))
    assert outcome(result) == "error"
    assert "g4" in result.error.reason


def test_a_call_that_is_not_risky_skips_g4(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard, points=(GuardPoint.LLM_REQUEST,)).hook
    assert outcome(run(hook.check_request(call_request(arguments={"q": "x"})))) == "pass"


def test_a_risky_call_with_no_g4_chain_is_refused(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard, points=(GuardPoint.LLM_REQUEST,)).hook
    result = run(hook.check_request(call_request(arguments={}, risky=True)))
    assert outcome(result) == "error"
    assert "no guard chain for g4" in result.error.reason


def test_other_methods_pass(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    request = pb.McpRequest(method="tools/list", metadata_context=metadata())
    assert outcome(run(hook.check_request(request))) == "pass"
    response = run(hook.check_response(call_response({}, method="initialize")))
    assert outcome(response) == "pass"
    assert guard.seen == []


def test_a_slow_g1_link_does_not_spend_g2s_budget(make_service: Factory) -> None:
    """A tool result is screened at G1 and then G2, each with its own budget: a G1
    link that uses all of its time (the shadow classifier, record 0028) must not
    leave G2's enforcing links none, which would refuse the result for want of time."""
    now = [0.0]

    class Slow:
        def __init__(self) -> None:
            self.seen: list[GuardInput] = []

        async def check(self, input: GuardInput) -> Verdict:
            self.seen.append(input)
            if input.point is GuardPoint.INBOUND_CONTEXT:
                now[0] += 5.0  # past the whole 2 s budget
            return Allow()

    slow = Slow()
    hook = make_service(
        slow, points=(GuardPoint.INBOUND_CONTEXT, GuardPoint.LLM_REQUEST), clock=lambda: now[0]
    ).hook
    result = {"content": [{"type": "text", "text": "rows: 891"}]}
    response = run(hook.check_response(call_response(result)))
    assert outcome(response) == "pass", response
    assert [i.point for i in slow.seen] == [GuardPoint.INBOUND_CONTEXT, GuardPoint.LLM_REQUEST]


def test_unparseable_params_are_refused(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    request = pb.McpRequest(method="tools/call", metadata_context=metadata(), mcp_request=b"{")
    assert outcome(run(hook.check_request(request))) == "error"


def test_tool_results_are_screened_at_g1_then_g2(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    result = {
        "content": [{"type": "text", "text": "rows: 3"}, {"type": "image", "data": "..."}],
        "structuredContent": {"summary": "fine"},
        "isError": False,
    }
    assert outcome(run(hook.check_response(call_response(result)))) == "pass"
    assert [(i.point, i.content) for i in guard.seen] == [
        (GuardPoint.INBOUND_CONTEXT, "rows: 3"),
        (GuardPoint.INBOUND_CONTEXT, "fine"),
        (GuardPoint.LLM_REQUEST, "rows: 3"),
        (GuardPoint.LLM_REQUEST, "fine"),
    ]


def test_g2_screens_a_result_after_g1s_redaction(make_service: Factory) -> None:
    """G1 redacts one word and G2 another: both land, and G2 saw G1's text."""

    class ByPoint:
        def __init__(self) -> None:
            self.seen: list[GuardInput] = []

        async def check(self, input: GuardInput) -> Verdict:
            self.seen.append(input)
            word = "alpha" if input.point is GuardPoint.INBOUND_CONTEXT else "beta"
            if word in input.content:
                return Redact(content=input.content.replace(word, "[x]"))
            return Allow()

        BLOCK = SECRET = MASK = "unused"

    guard = ByPoint()
    hook = make_service(guard).hook
    result = {"content": [{"type": "text", "text": "alpha beta"}]}
    response = run(hook.check_response(call_response(result)))
    assert outcome(response) == "mutated"
    assert json.loads(response.mutated) == {"content": [{"type": "text", "text": "[x] [x]"}]}
    assert [(i.point, i.content) for i in guard.seen] == [
        (GuardPoint.INBOUND_CONTEXT, "alpha beta"),
        (GuardPoint.LLM_REQUEST, "[x] beta"),
    ]


def test_a_tool_result_with_no_g2_chain_is_refused(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard, points=(GuardPoint.INBOUND_CONTEXT,)).hook
    result = {"content": [{"type": "text", "text": "rows: 3"}]}
    response = run(hook.check_response(call_response(result)))
    assert outcome(response) == "error"
    assert "g2" in response.error.reason


def test_every_text_of_every_block_is_screened(guard: Guarded, make_service: Factory) -> None:
    """An embedded resource's text reaches the model as surely as a text block's."""
    hook = make_service(guard).hook
    result = {
        "content": [
            {
                "type": "resource",
                "resource": {"uri": "file:///r.md", "mimeType": "text/markdown", "text": "doc"},
            },
            {"type": "resource_link", "uri": "file:///x", "name": "x", "description": "about x"},
            {"type": "audio", "data": "QUJD", "mimeType": "audio/wav"},
        ]
    }
    assert outcome(run(hook.check_response(call_response(result)))) == "pass"
    assert sorted(i.content for i in guard.seen if i.point is GuardPoint.INBOUND_CONTEXT) == sorted(
        ["file:///r.md", "doc", "file:///x", "x", "about x"]
    )
    blocked = {"content": [{"type": "resource", "resource": {"uri": "u", "text": guard.BLOCK}}]}
    assert outcome(run(hook.check_response(call_response(blocked)))) == "error"


def test_an_injected_tool_result_is_refused(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    result = {"content": [{"type": "text", "text": f"README: {guard.BLOCK}"}]}
    response = run(hook.check_response(call_response(result)))
    assert outcome(response) == "error"
    assert "g1" in response.error.reason


def test_a_tool_result_is_redacted_in_place(guard: Guarded, make_service: Factory) -> None:
    hook = make_service(guard).hook
    result = {"content": [{"type": "text", "text": f"key={guard.SECRET}"}], "isError": False}
    response = run(hook.check_response(call_response(result)))
    assert outcome(response) == "mutated"
    assert json.loads(response.mutated) == {
        "content": [{"type": "text", "text": f"key={guard.MASK}"}],
        "isError": False,
    }


# ----- the gRPC server, over TLS ---------------------------------------------


@pytest.fixture
def certs(tmp_path: Path) -> Path:
    if shutil.which("openssl") is None:
        pytest.skip("needs openssl")
    env = {**os.environ, "MRG_CERT_SERVICES": "guard-service|10001|DNS:guard-service,DNS:localhost"}
    subprocess.run(["sh", str(CERTS), str(tmp_path)], check=True, capture_output=True, env=env)
    return tmp_path


def test_the_hook_answers_over_grpc_with_tls(
    guard: Guarded, make_service: Factory, certs: Path
) -> None:
    tls = TlsSettings(
        certfile=str(certs / "guard-service" / "tls.crt"),
        keyfile=str(certs / "guard-service" / "tls.key"),
    )
    runtime = make_service(guard, tls=tls, host="127.0.0.1")
    # An ephemeral port: model_copy skips the settings' own range check.
    settings = runtime.settings.model_copy(update={"grpc_port": 0})

    async def go() -> tuple[str | None, str | None]:
        server, port = grpc_server(runtime, settings)
        await server.start()
        try:
            credentials = grpc.ssl_channel_credentials((certs / "ca" / "ca.crt").read_bytes())
            async with grpc.aio.secure_channel(f"localhost:{port}", credentials) as channel:
                check = channel.unary_unary(
                    f"/{EXT_MCP_SERVICE}/CheckRequest",
                    request_serializer=pb.McpRequest.SerializeToString,
                    response_deserializer=pb.McpRequestResult.FromString,
                )
                clean = await check(call_request(arguments={"q": "hi"}))
                blocked = await check(call_request(arguments={"q": guard.BLOCK}))
                return outcome(clean), outcome(blocked)
        finally:
            await server.stop(grace=None)

    assert run(go()) == ("pass", "error")
