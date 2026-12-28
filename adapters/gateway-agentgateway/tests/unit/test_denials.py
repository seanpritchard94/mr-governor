"""agentgateway's denial table (moved here from the core's tools port, plan 2.2)."""

import pytest

from governor_core.ports.tools import RpcErrorReply, is_denial, is_limit_refusal
from governor_gateway_agentgateway import AGENTGATEWAY_DENIALS


@pytest.mark.parametrize(
    ("reply", "denied"),
    [
        (RpcErrorReply(400, -32602, "unknown resource"), True),
        (RpcErrorReply(400, -32602, "Unknown Resource "), True),
        (RpcErrorReply(400, -32602, "invalid params: missing 'x'"), False),
        (RpcErrorReply(403, None, "authorization failed"), True),
        (RpcErrorReply(401, None, "unauthorized"), False),
        (RpcErrorReply(500, -32603, "unknown target"), False),
    ],
)
def test_agentgateway_denials_are_recognised_on_the_wire(
    reply: RpcErrorReply, denied: bool
) -> None:
    assert is_denial(reply, AGENTGATEWAY_DENIALS) is denied


LIMIT_TEXT = "rate limit exceeded (retry after 31535999s; limit 3, remaining 0)"


@pytest.mark.parametrize(
    ("is_error", "text", "headers", "refused"),
    [
        (True, LIMIT_TEXT, {"x-ratelimit-remaining": "0", "x-ratelimit-limit": "3"}, True),
        (True, LIMIT_TEXT, {"X-RateLimit-Remaining": "0"}, True),
        (False, LIMIT_TEXT, {"x-ratelimit-remaining": "0"}, False),
        (True, LIMIT_TEXT, {}, False),
        (True, LIMIT_TEXT, {"x-ratelimit-remaining": "1"}, False),
        (True, "the tool failed", {"x-ratelimit-remaining": "0"}, False),
    ],
    ids=["measured", "header-case", "not-an-error", "no-header", "not-spent", "tool-error"],
)
def test_the_over_limit_result_is_recognised_by_text_and_header(
    is_error: bool, text: str, headers: dict[str, str], refused: bool
) -> None:
    """Spike S1's ``call_over_budget``: HTTP 200, an error result and ``remaining: 0`` (plan 2.4)."""
    assert (
        is_limit_refusal(
            is_error=is_error, text=text, headers=headers, signatures=AGENTGATEWAY_DENIALS
        )
        is refused
    )


def test_the_limit_shape_is_not_a_json_rpc_denial() -> None:
    assert not is_denial(RpcErrorReply(200, None, LIMIT_TEXT), AGENTGATEWAY_DENIALS)
