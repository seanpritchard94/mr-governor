"""The engine-side tool facade: a denial is recorded on the run and fails it,
whatever the policy hook does with the error."""

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

import pytest

from governor_core.engine_tools import (
    DenialLedger,
    EngineTools,
    MissingGrantError,
    ensure_no_denials,
    run_policy_hook,
    verify_declared_tools,
)
from governor_core.policy import QualifiedTool
from governor_core.ports.tools import (
    DenialSignature,
    RpcErrorReply,
    StubToolSession,
    ToolAuthorizationError,
    is_denial,
)
from governor_core.types import ToolResult, ToolSpec

NOW = datetime(2026, 12, 27, tzinfo=UTC)
SEED = QualifiedTool.parse("notes/seed_config")
INSPECT = QualifiedTool.parse("notes/inspect")


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _tools() -> tuple[EngineTools, DenialLedger, StubToolSession]:
    session = StubToolSession({"notes/inspect": ToolResult(text="ok")})
    ledger = DenialLedger()
    return EngineTools(session, ledger, clock=lambda: NOW), ledger, session


def test_an_allowed_call_returns_the_result_and_records_nothing() -> None:
    tools, ledger, session = _tools()
    assert run(tools.call(INSPECT, {"x": 1})).text == "ok"
    assert run(tools.call("notes/inspect")).text == "ok"
    assert ledger.denials == ()
    assert [c.name for c in session.calls] == ["notes/inspect", "notes/inspect"]
    assert session.calls[0].id != session.calls[1].id


def test_a_denial_is_recorded_then_raised() -> None:
    tools, ledger, _ = _tools()
    with pytest.raises(ToolAuthorizationError):
        run(tools.call(SEED))
    [denial] = ledger.denials
    assert (denial.tool, denial.hook, denial.occurred_at) == (SEED, None, NOW)


def test_a_hook_that_swallows_the_denial_still_fails_the_run() -> None:
    tools, ledger, _ = _tools()

    async def preflight() -> str:
        try:
            await tools.call(SEED)
        except ToolAuthorizationError:
            pass  # a buggy policy that skips the action
        return "proceed"

    with pytest.raises(MissingGrantError) as raised:
        run(run_policy_hook(ledger, "preflight", preflight))
    assert raised.value.after == "preflight"
    assert [d.hook for d in raised.value.denials] == ["preflight"]


def test_a_denial_wins_over_another_error_the_hook_raises() -> None:
    tools, ledger, _ = _tools()

    async def on_phase_end() -> None:
        try:
            await tools.call(SEED)
        except ToolAuthorizationError:
            raise RuntimeError("policy bug") from None

    with pytest.raises(MissingGrantError) as raised:
        run(run_policy_hook(ledger, "on_phase_end", on_phase_end))
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_a_hook_with_no_denial_returns_its_value_and_its_errors_pass_through() -> None:
    tools, ledger, _ = _tools()

    async def ok() -> str:
        await tools.call(INSPECT)
        return "done"

    async def broken() -> None:
        raise ValueError("bad input")

    assert run(run_policy_hook(ledger, "finalize", ok)) == "done"
    with pytest.raises(ValueError):
        run(run_policy_hook(ledger, "finalize", broken))
    assert ledger.current_hook is None


def test_an_earlier_denial_fails_every_later_hook() -> None:
    tools, ledger, _ = _tools()
    with pytest.raises(ToolAuthorizationError):
        run(tools.call(SEED))
    with pytest.raises(MissingGrantError):
        ensure_no_denials(ledger, after="on_phase_start")

    async def nothing() -> None:
        return None

    with pytest.raises(MissingGrantError):
        run(run_policy_hook(ledger, "on_phase_start", nothing))


def test_verify_declared_tools_catches_a_stale_gateway_configuration() -> None:
    session = StubToolSession({}, specs=[ToolSpec(name="notes/inspect")])
    run(verify_declared_tools(session, {INSPECT}))
    with pytest.raises(MissingGrantError) as raised:
        run(verify_declared_tools(session, {INSPECT, SEED}))
    assert raised.value.missing == frozenset({SEED})


def test_verify_declared_tools_returns_the_optional_tools_it_did_not_list() -> None:
    """Optional tools (a target that fails open, plan 4.4) never fail the check."""
    recall = QualifiedTool.parse("memory/recall_memory")
    session = StubToolSession({}, specs=[ToolSpec(name="notes/inspect")])
    assert run(verify_declared_tools(session, {INSPECT}, optional={recall})) == {recall}
    listed = StubToolSession(
        {}, specs=[ToolSpec(name="notes/inspect"), ToolSpec(name="memory/recall_memory")]
    )
    assert run(verify_declared_tools(listed, {INSPECT}, optional={recall})) == frozenset()
    with pytest.raises(MissingGrantError):
        run(verify_declared_tools(session, {INSPECT, SEED}, optional={recall}))


@pytest.mark.parametrize(
    ("reply", "denied"),
    [
        (RpcErrorReply(400, -32602, "unknown resource"), True),
        (RpcErrorReply(200, -32602, " Unknown Resource "), True),
        (RpcErrorReply(400, -32602, "invalid params"), False),
        (RpcErrorReply(403, None, "anything"), True),
        (RpcErrorReply(401, None, "unauthorized"), False),
    ],
)
def test_is_denial_matches_any_signature(reply: RpcErrorReply, denied: bool) -> None:
    # A gateway's own table lives in its adapter (agentgateway's is tested there).
    signatures = (
        DenialSignature(code=-32602, message="unknown resource"),
        DenialSignature(http_status=403),
    )
    assert is_denial(reply, signatures) is denied
