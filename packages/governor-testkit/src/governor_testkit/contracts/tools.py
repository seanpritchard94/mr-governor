"""The ``ToolSession`` contract.

The adapter's ``open_session`` fixture opens a session, under a token for
:data:`CONTRACT_ROLE`, on a gateway that serves the sample MCP server
(:func:`governor_testkit.sample_server.sample_server`) as target
``contract``, with the role holding :data:`GRANTED` and not :data:`DENIED`.
A stub without a gateway may serve canned results for the same calls
instead.

It checks what every caller relies on: qualified names, a denial raised as
``ToolAuthorizationError`` naming the tool, a tool's own failure returned as
an error result, a job handle polled to its result, and an unqualified name
refused before any request.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager

import pytest

from governor_core.policy.names import QualifiedTool
from governor_core.ports.tools import ToolAuthorizationError, ToolNameError, ToolSession
from governor_core.types.tools import ToolCall, ToolResult, ToolSpec
from governor_testkit.contracts._support import run

__all__ = [
    "CONTRACT_ROLE",
    "DENIED",
    "ECHO",
    "FAIL",
    "GRANTED",
    "JOB_STATUS",
    "SLOW",
    "OpenSession",
    "ToolSessionContract",
    "stub_results",
]

CONTRACT_ROLE = "contract.agent"
ECHO = QualifiedTool.parse("contract/echo")
FAIL = QualifiedTool.parse("contract/fail")
SLOW = QualifiedTool.parse("contract/slow")
JOB_STATUS = QualifiedTool.parse("contract/get_job_status")
DENIED = QualifiedTool.parse("contract/secret")
GRANTED = frozenset({ECHO, FAIL, SLOW, JOB_STATUS})
"""The role's tools. The job-status tool is granted, as to every DS role (architecture 7.1)."""

type OpenSession = Callable[[], AbstractAsyncContextManager[ToolSession]]


def stub_results() -> dict[str, ToolResult]:
    """Canned results that answer the contract's calls, for a stub session."""
    return {
        str(ECHO): ToolResult(text="hello", structured_content={"text": "hello"}),
        str(FAIL): ToolResult(text="it failed", is_error=True),
        str(SLOW): ToolResult(text="later", structured_content={"text": "later"}),
    }


def _call(name: str, **arguments: str) -> ToolCall:
    return ToolCall(id="contract-1", name=name, arguments=dict(arguments))


class ToolSessionContract:
    @pytest.fixture
    def open_session(self) -> OpenSession:
        raise NotImplementedError("override open_session")

    def test_satisfies_the_protocol(self, open_session: OpenSession) -> None:
        async def go() -> None:
            async with open_session() as session:
                assert isinstance(session, ToolSession)

        run(go())

    def test_lists_qualified_names_of_granted_tools_only(self, open_session: OpenSession) -> None:
        async def go() -> tuple[ToolSpec, ...]:
            async with open_session() as session:
                return await session.list_tools()

        specs = run(go())
        names = {QualifiedTool.parse(spec.name) for spec in specs}
        assert {ECHO, FAIL, SLOW} <= names
        assert DENIED not in names
        assert names <= GRANTED
        for spec in specs:
            assert spec.input_schema.get("type") == "object"

    def test_call_returns_text_and_structured_content(self, open_session: OpenSession) -> None:
        async def go() -> ToolResult:
            async with open_session() as session:
                return await session.call_tool(_call(str(ECHO), text="hello"))

        result = run(go())
        assert not result.is_error
        assert result.structured_content == {"text": "hello"}

    def test_a_tool_failure_is_an_error_result(self, open_session: OpenSession) -> None:
        async def go() -> ToolResult:
            async with open_session() as session:
                return await session.call_tool(_call(str(FAIL), reason="it failed"))

        assert run(go()).is_error

    def test_a_job_is_polled_to_its_result(self, open_session: OpenSession) -> None:
        async def go() -> ToolResult:
            async with open_session() as session:
                return await session.call_tool(_call(str(SLOW), text="later"))

        result = run(go())
        assert not result.is_error
        assert result.structured_content == {"text": "later"}

    def test_a_denial_raises_naming_the_tool(self, open_session: OpenSession) -> None:
        async def go() -> None:
            async with open_session() as session:
                await session.call_tool(_call(str(DENIED)))

        with pytest.raises(ToolAuthorizationError) as caught:
            run(go())
        assert caught.value.tool == DENIED

    def test_an_unqualified_name_is_refused(self, open_session: OpenSession) -> None:
        async def go() -> None:
            async with open_session() as session:
                await session.call_tool(_call(ECHO.tool, text="hello"))

        with pytest.raises(ToolNameError):
            run(go())
