"""The contract every domain MCP server built on the kit must meet.

It is not a port's suite (a tool server is a container, not an adapter), so
it is not in :data:`~governor_testkit.contracts.CONTRACTS`. A domain's tool
server runs it from its ``tests/contract/``::

    class TestDsTools(KitToolServerContract):
        @pytest.fixture
        def kit(self) -> KitServer:
            return build_server(...)

        @pytest.fixture
        def fenced_call(self) -> tuple[str, dict[str, object]]:
            return "list_datasets", {}

It checks what the engine, the gateway and the catalog rely on: every
listed tool carries the kit's marks; the kit's standard tools are served,
with the control-plane tools engine-only and unfenced; every input schema
refuses arguments it does not declare (CLAUDE.md, model-generated tool
arguments), and the server refuses them too; and a fenced tool is refused
outside a visit, then accepted once the visit is open.
"""

from __future__ import annotations

from typing import Any

import pytest

from governor_core.types.tools import REFUSAL_CODE_KEY
from governor_mcp_kit.protocol import (
    CONTROL_PLANE_TOOLS,
    JOB_STATUS_TOOL,
    STANDARD_TOOLS,
    ErrorCode,
    marks_of,
)
from governor_mcp_kit.server import KitServer
from governor_testkit.contracts._support import run

__all__ = ["KitToolServerContract"]

_UNKNOWN_ARGUMENT = "__not_a_parameter__"


def _code(result: Any) -> object:
    # Any: an MCP CallToolResult.
    content = result.structured_content or {}
    return content.get(REFUSAL_CODE_KEY)


class KitToolServerContract:
    """Override :meth:`kit` and :meth:`fenced_call`."""

    @pytest.fixture
    def kit(self) -> KitServer:
        raise NotImplementedError("return the server under test")

    @pytest.fixture
    def fenced_call(self) -> tuple[str, dict[str, object]]:
        """An inline fenced tool and arguments it accepts, which answers without error."""
        raise NotImplementedError("name a fenced inline tool and valid arguments")

    def test_every_tool_is_marked(self, kit: KitServer) -> None:
        for tool in kit.listing():
            marks_of(tool.meta)  # raises on missing or malformed marks

    def test_the_standard_tools_are_served(self, kit: KitServer) -> None:
        marks = kit.marks()
        assert set(STANDARD_TOOLS) <= set(marks)
        assert marks[JOB_STATUS_TOOL].job_status
        for name in CONTROL_PLANE_TOOLS:
            assert marks[name].engine_only and not marks[name].fenced

    def test_engine_only_tools_are_not_fenced(self, kit: KitServer) -> None:
        for name, marks in kit.marks().items():
            if marks.engine_only:
                assert not marks.fenced, name

    def test_every_schema_forbids_unknown_arguments(self, kit: KitServer) -> None:
        for tool in kit.listing():
            assert tool.input_schema.get("additionalProperties") is False, tool.name

    def test_unknown_arguments_are_refused(self, kit: KitServer) -> None:
        for tool in kit.listing():
            result = run(kit.call(tool.name, {_UNKNOWN_ARGUMENT: 1}))
            assert result.is_error, tool.name
            assert _code(result) == ErrorCode.INVALID_PARAMS, tool.name

    def test_a_fenced_tool_needs_an_open_visit(
        self, kit: KitServer, fenced_call: tuple[str, dict[str, object]]
    ) -> None:
        name, arguments = fenced_call
        assert kit.marks()[name].fenced and kit.marks()[name].job is None

        async def body() -> None:
            refused = await kit.call(name, arguments)
            assert refused.is_error and _code(refused) == ErrorCode.VISIT_CLOSED
            opened = await kit.call("open_visit", {"visit": 0, "sub": "run-1/phase-0"})
            assert not opened.is_error
            accepted = await kit.call(name, arguments)
            assert not accepted.is_error, accepted.content
            await kit.call("cancel_jobs", {"visit": 0})
            again = await kit.call(name, arguments)
            assert _code(again) == ErrorCode.VISIT_CLOSED

        run(body())
