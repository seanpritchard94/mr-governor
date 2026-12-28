"""How agentgateway v1.8.1 says "denied by policy" on the wire (decision record 0001).

A ``ToolSession`` over agentgateway classifies each JSON-RPC error reply with
:func:`governor_core.ports.tools.is_denial` against this table, so the core's
:class:`~governor_core.ports.tools.ToolAuthorizationError` carries no wire
detail. The composition root (the worker's and the engine's wiring) hands the
table to the session; the testkit's fake gateway uses it too, so both
classify the same shapes.
"""

from __future__ import annotations

from governor_core.ports.tools import DenialSignature, GatewaySignature, LimitRefusalSignature

__all__ = ["AGENTGATEWAY_DENIALS"]

AGENTGATEWAY_DENIALS: tuple[GatewaySignature, ...] = (
    DenialSignature(code=-32602, message="unknown resource"),
    DenialSignature(http_status=403),
    LimitRefusalSignature(
        text_prefix="rate limit exceeded", header="x-ratelimit-remaining", header_value="0"
    ),
)
"""agentgateway v1.8.1's denials.

A role or ``deny`` overlay denial is JSON-RPC ``-32602 "unknown resource"``
(sent with HTTP 400). ``-32602`` alone is not a denial: it also means invalid
parameters, from the gateway or a tool server. HTTP 403 means the run binding
refused the token (another run's endpoint), which is an authorization failure
too. A 401 (no valid token) is not a denial: the session reports it as a
failure of its own.

A call over the token's tool-call limit (``localRateLimit`` keyed by
``jwt.sub``, plan 2.2) is answered with HTTP 200 and an error result whose
text starts ``rate limit exceeded``, with ``x-ratelimit-remaining: 0`` on the
response (spike S1, ``call_over_budget``). Both must match, so a tool's own
error text alone is never taken for the gateway's refusal (plan 2.4).
"""
