"""agentgateway's denial table (moved here from the core's tools port, plan 2.2)."""

import pytest

from governor_core.ports.tools import RpcErrorReply, is_denial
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
