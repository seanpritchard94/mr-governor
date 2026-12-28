"""``refuse_before_gateway``: what every runtime refuses itself, before the gateway (plan 2.4)."""

from governor_core.policy.names import QualifiedTool
from governor_core.ports.runtime import refuse_before_gateway
from governor_core.types.directives import BacktrackDirective
from governor_core.types.tools import ToolCall

FORBID = BacktrackDirective(forbidden_tools=frozenset({QualifiedTool.parse("t/fit")}))


def test_an_unqualified_name_is_refused() -> None:
    refused = refuse_before_gateway(ToolCall(id="c", name="fit"), None)
    assert refused is not None and refused.is_error
    assert "Unknown tool 'fit'" in refused.text


def test_a_tool_the_directive_forbids_is_refused() -> None:
    refused = refuse_before_gateway(ToolCall(id="c", name="t/fit"), FORBID)
    assert refused is not None and refused.is_error
    assert "forbidden by the inbound directive" in refused.text and "t/fit" in refused.text


def test_any_other_call_goes_to_the_gateway() -> None:
    assert refuse_before_gateway(ToolCall(id="c", name="t/fit"), None) is None
    assert refuse_before_gateway(ToolCall(id="c", name="t/score"), FORBID) is None
