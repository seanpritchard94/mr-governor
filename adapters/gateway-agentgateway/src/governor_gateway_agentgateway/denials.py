"""How agentgateway v1.8.1 says "denied by policy" on the wire (decision record 0001).

A ``ToolSession`` over agentgateway classifies each JSON-RPC error reply with
:func:`governor_core.ports.tools.is_denial` against this table, so the core's
:class:`~governor_core.ports.tools.ToolAuthorizationError` carries no wire
detail. The composition root (the worker's and the engine's wiring) hands the
table to the session; the testkit's fake gateway uses it too, so both
classify the same shapes.
"""

from __future__ import annotations

from governor_core.ports.tools import DenialSignature

__all__ = ["AGENTGATEWAY_DENIALS"]

AGENTGATEWAY_DENIALS: tuple[DenialSignature, ...] = (
    DenialSignature(code=-32602, message="unknown resource"),
    DenialSignature(http_status=403),
)
"""agentgateway v1.8.1's denials.

A role or ``deny`` overlay denial is JSON-RPC ``-32602 "unknown resource"``
(sent with HTTP 400). ``-32602`` alone is not a denial: it also means invalid
parameters, from the gateway or a tool server. HTTP 403 means the run binding
refused the token (another run's endpoint), which is an authorization failure
too. A 401 (no valid token) is not a denial: the session reports it as a
failure of its own.
"""
