"""agentgateway's MCP guardrail hook: gRPC ``agentgateway.dev.ext_mcp.ExtMcp`` (G1, G2, G4).

The contract is decision record 0002's: ``CheckRequest(McpRequest)`` before a
call reaches its target and ``CheckResponse(McpResponse)`` before its result
reaches the client. ``metadata_context`` holds the CEL values the gateway
configuration names, which the policy compiler emits from the domain's
marks (plan 6.7, ``mcp-guardrails.yaml``): ``sub`` (``jwt.sub``), ``tool``
(the qualified ``target/tool``) and ``risky`` (``mcp.tool.target + "/" +
mcp.tool.name in [...]``). Every call to the configured methods arrives here,
risky or not, so guard-service is on the path of every tool call.

``tools/call`` requests:

- **G2** screens every string in the arguments (decision record 0002: the LLM
  webhooks never see tool-call arguments, so a secret the model copies into
  one is caught here). An enforced redaction rewrites that string in place
  and the call goes on with the mutated params.
- **G4** screens a risky call (the tool's name and its arguments). A call
  whose ``risky`` flag is missing counts as risky: the gateway drops a
  metadata key whose expression fails. The name is the qualified ``tool``
  from the metadata, the form the domain marks and G4's question is
  calibrated on; without it, the params' name (which the gateway has
  stripped of its target prefix).

``tools/call`` responses: **G1**, then **G2**, screen every string of every
content block (text, an embedded resource's text, a link's name and
description; not the block type, MIME types or base64 bytes) and of the
structured content. On the Anthropic wire the request webhook never sees
tool results (decision record 0033), so this is where G1 screens them for
both wire protocols, once per result, and where G2 (secrets and personal
data on their way to the model's provider, plan 6.2) does.

A run's **engine token** (``<run_id>/engine``) is not screened: the engine's
own calls (seeding, checkpoints, reports) never reach a model, and the
gateway sets ``sub`` from the verified token, so a worker cannot claim it.

``tools/list`` responses (**G7**, plan 6.4): every listing the gateway
returns to a token other than the engine's own (``<run_id>/engine`` and
``<run_id>/catalog``, whose listings the engine compares itself at preflight
and at each visit) is compared with the pinned catalog
(:meth:`~governor_core.policy.pinned.PinnedCatalog.shown_drift`), and one
that adds, changes or repeats a tool is refused. With no catalog configured,
every such listing is refused: G7 has no off mode. This closes what the
engine's own comparison cannot: a third-party server that answers the
engine's catalog token with the approved listing and a worker's token with
another (record 0022). The catalog is read for every listing, so a
re-approval needs no restart (it is parsed again only when the file
changes). Names arrive as ``<target>_<tool>``
(``prefixMode: always``; target names hold no underscore).

Other methods pass. Any failure refuses (fail closed); the gateway also fails
closed when the hook is unreachable (``failureMode: failClosed``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import grpc
from google.protobuf import struct_pb2

from governor_core.engine.tokens import is_catalog_sub, is_engine_sub
from governor_core.errors import ConfigurationError
from governor_core.policy.pinned import PinnedCatalogSource
from governor_core.ports.guard import GuardPoint
from governor_core.types.tools import ToolSpec
from governor_guard_service._proto import ext_mcp_pb2 as pb
from governor_guard_service.screening import Item, ItemResult, Screener

__all__ = ["EXT_MCP_SERVICE", "McpHook", "ext_mcp_handler"]

_log = logging.getLogger(__name__)

EXT_MCP_SERVICE = "agentgateway.dev.ext_mcp.ExtMcp"
TOOLS_CALL = "tools/call"
TOOLS_LIST = "tools/list"

# Any: JSON values parsed from the gateway's raw JSON-RPC bytes, walked by type.
type Json = Any


class _Refused(Exception):
    """The hook refuses the call or the result."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(slots=True)
class _Leaf:
    """A string inside a JSON value, and how to put a replacement back."""

    text: str
    put: Callable[[str], None]


def _cannot_redact(text: str) -> None:
    raise _Refused("guard-service: a bare string cannot be redacted in place")


_NOT_TEXT = frozenset({"type", "mimeType", "data", "blob"})
"""Content-block keys that hold no text for the model: the block kind, a MIME
type, and base64 image, audio or resource bytes."""


def _string_leaves(
    value: Json,
    put: Callable[[str], None] = _cannot_redact,
    *,
    skip: frozenset[str] = frozenset(),
) -> list[_Leaf]:
    """Every string in ``value``, except under a dict key in ``skip``."""
    if isinstance(value, str):
        return [_Leaf(value, put)]
    leaves: list[_Leaf] = []
    if isinstance(value, dict):
        for key in list(value):
            if key not in skip:
                leaves += _string_leaves(value[key], _setter(value, key), skip=skip)
    elif isinstance(value, list):
        for index in range(len(value)):
            leaves += _string_leaves(value[index], _setter(value, index), skip=skip)
    return leaves


def _setter(container: Json, key: Json) -> Callable[[str], None]:
    def put(text: str) -> None:
        container[key] = text

    return put


@dataclass(frozen=True, slots=True)
class _Metadata:
    sub: str | None
    tool: str | None
    risky: bool


def _string_field(context: struct_pb2.Struct, key: str) -> str | None:
    fields = context.fields
    if key not in fields or fields[key].WhichOneof("kind") != "string_value":
        return None
    return fields[key].string_value or None


def _metadata(context: struct_pb2.Struct) -> _Metadata:
    """The call's ``sub``, qualified ``tool`` and whether it is risky (a
    missing or non-boolean flag is risky)."""
    fields = context.fields
    risky_value = fields["risky"] if "risky" in fields else None
    risky = (
        True
        if risky_value is None or risky_value.WhichOneof("kind") != "bool_value"
        else risky_value.bool_value
    )
    return _Metadata(_string_field(context, "sub"), _string_field(context, "tool"), risky)


class McpHook:
    """The hook's logic, apart from gRPC."""

    def __init__(self, screener: Screener, catalog: PinnedCatalogSource | None = None) -> None:
        self._screener = screener
        self._catalog = catalog

    async def check_request(self, request: pb.McpRequest) -> pb.McpRequestResult:
        try:
            mutated = await self._request(request)
        except _Refused as refused:
            return pb.McpRequestResult(error=_error(refused.reason))
        except Exception:
            _log.exception("MCP request screening failed")
            return pb.McpRequestResult(error=_error("guard-service: screening failed"))
        if mutated is not None:
            return pb.McpRequestResult(mutated=mutated)
        return _passed(pb.McpRequestResult())

    async def check_response(self, request: pb.McpResponse) -> pb.McpResponseResult:
        try:
            mutated = await self._response(request)
        except _Refused as refused:
            return pb.McpResponseResult(error=_error(refused.reason))
        except Exception:
            _log.exception("MCP response screening failed")
            return pb.McpResponseResult(error=_error("guard-service: screening failed"))
        if mutated is not None:
            return pb.McpResponseResult(mutated=mutated)
        return _passed(pb.McpResponseResult())

    async def _request(self, request: pb.McpRequest) -> bytes | None:
        if request.method != TOOLS_CALL:
            return None
        meta = _metadata(request.metadata_context)
        sub, risky = meta.sub, meta.risky
        if sub is not None and is_engine_sub(sub):
            return None
        params = _parse(request.mcp_request if request.HasField("mcp_request") else b"")
        if not isinstance(params, dict):
            raise _Refused("guard-service: tools/call without params")
        name = params.get("name")
        arguments = params.get("arguments")
        leaves = _string_leaves(arguments)
        items = [Item(GuardPoint.LLM_REQUEST, leaf.text) for leaf in leaves]
        if risky:
            # The tool first, so a classifier asking about a long call in
            # windows sees the tool in each one (decision_guard's ``head_chars``);
            # the arguments sorted, so one call always hashes the same.
            call = (
                f'{{"tool": {json.dumps(meta.tool or name)}, '
                f'"arguments": {json.dumps(arguments, sort_keys=True)}}}'
            )
            items.append(Item(GuardPoint.TOOL_AUTHORIZATION, call))
        results = await self._screener.screen(
            items, sub=sub, deadline=self._screener.deadline(), hook="mcp.request"
        )
        _refuse_blocks(results)
        changed = _apply(leaves, results[: len(leaves)])
        if risky and results[-1].redacted is not None:
            raise _Refused(f"{GuardPoint.TOOL_AUTHORIZATION.value}: risky call needs redaction")
        return json.dumps(params).encode() if changed else None

    async def _response(self, request: pb.McpResponse) -> bytes | None:
        if request.method == TOOLS_LIST:
            sub = _metadata(request.metadata_context).sub
            # The engine's own listings: its preflight and each visit's
            # third-party recheck compare them with the catalog itself (plan
            # 6.6), and ``mrg catalog approve --live`` lists a changed target
            # through them to pin it, which a refusal here would make
            # impossible. Every token a worker holds is a phase token, and the
            # engine's ``GET /catalog/tools``, which relays a catalog-token
            # listing, answers only the operator's key (record 0028, item 5),
            # so no listing a worker can obtain is skipped.
            if sub is None or not (is_engine_sub(sub) or is_catalog_sub(sub)):
                await self._compare_listing(_parse(request.mcp_response))
            return None
        if request.method != TOOLS_CALL:
            return None
        sub = _metadata(request.metadata_context).sub
        if sub is not None and is_engine_sub(sub):
            return None
        result = _parse(request.mcp_response)
        if not isinstance(result, dict):
            raise _Refused("guard-service: tools/call result is not an object")
        # Every string of every block, not only text blocks' ``text``: an
        # embedded resource's text or a link's description reaches the model
        # too. Only the fields that are not model-readable text are skipped.
        leaves = _string_leaves(result.get("content"), skip=_NOT_TEXT) + _string_leaves(
            result.get("structuredContent")
        )
        # G1, then G2 on what G1 left: a result reaches the model inside the
        # next request, whose webhook does not see it on the Anthropic wire
        # (decision record 0033), so this is G2's only look at it too. In
        # turn, not together, so G2 screens G1's redaction and the two never
        # rewrite one string in different ways. Each point has a budget of
        # its own, as at the webhook: with one shared budget a slow G1 link
        # (the shadow classifier) would spend G2's, and G2's enforcing links
        # would then refuse the result for want of time, so a link that may
        # not act would decide the call.
        changed = False
        for point in (GuardPoint.INBOUND_CONTEXT, GuardPoint.LLM_REQUEST):
            items = [Item(point, leaf.text) for leaf in leaves]
            results = await self._screener.screen(
                items, sub=sub, deadline=self._screener.deadline(), hook="mcp.response"
            )
            _refuse_blocks(results)
            changed = _apply(leaves, results) or changed
        return json.dumps(result).encode() if changed else None

    async def _compare_listing(self, result: Json) -> None:
        """Refuse a listing that differs from the pinned catalog (G7); pass it otherwise."""
        if self._catalog is None:
            # G7 has no off mode: a listing nothing can compare is refused.
            raise _Refused("guard-service: no pinned tool catalog to compare the listing with")
        try:
            pinned = await self._catalog.load()
        except ConfigurationError as exc:
            _log.error("Cannot read the pinned tool catalog: %s", exc)
            raise _Refused("guard-service: the pinned tool catalog cannot be read") from exc
        drift = pinned.shown_drift(_listed(result))
        if drift:
            listed = ", ".join(str(d) for d in drift)
            _log.warning("Refused a tools/list that differs from the pinned catalog: %s", listed)
            raise _Refused(f"blocked by guard-service (g7): the listing differs ({listed})")


def _listed(result: Json) -> list[ToolSpec]:
    """A ``tools/list`` result's tools, with qualified names (``<target>/<tool>``)."""
    if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
        raise _Refused("guard-service: a tools/list result without tools")
    specs: list[ToolSpec] = []
    for tool in result["tools"]:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            raise _Refused("guard-service: a listed tool without a name")
        target, underscore, name = tool["name"].partition("_")
        if not underscore or not target or not name:
            raise _Refused(f"guard-service: tool {tool['name']!r} names no target")
        try:
            specs.append(
                ToolSpec(
                    name=f"{target}/{name}",
                    description=tool.get("description") or "",
                    input_schema=tool.get("inputSchema") or {"type": "object"},
                    output_schema=tool.get("outputSchema"),
                )
            )
        except ValueError as exc:
            raise _Refused(f"guard-service: tool {tool['name']!r} does not parse") from exc
    return specs


def _parse(raw: bytes) -> Json:
    try:
        return json.loads(raw) if raw else None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _Refused("guard-service: the JSON-RPC body did not parse") from exc


def _refuse_blocks(results: list[ItemResult]) -> None:
    for result in results:
        if result.blocked:
            reason = getattr(result.verdict, "reason", "")
            raise _Refused(f"blocked by guard-service ({result.item.point.value}): {reason}")


def _apply(leaves: list[_Leaf], results: list[ItemResult]) -> bool:
    """Put each redaction back in place (and in the leaf, for a later point)."""
    changed = False
    for leaf, result in zip(leaves, results, strict=True):
        if result.redacted is not None:
            leaf.put(result.redacted)
            leaf.text = result.redacted
            changed = True
    return changed


def _passed[R: (pb.McpRequestResult, pb.McpResponseResult)](result: R) -> R:
    """Set the ``pass`` arm of the result's oneof (``pass`` is a Python keyword)."""
    getattr(result, "pass").SetInParent()
    return result


def _error(reason: str) -> pb.AuthorizationError:
    return pb.AuthorizationError(code=pb.AuthorizationError.PERMISSION_DENIED, reason=reason)


def ext_mcp_handler(hook: McpHook) -> grpc.GenericRpcHandler:
    """The ``ExtMcp`` service as a generic handler, so no generated servicer code is needed."""

    async def check_request(request: pb.McpRequest, context: object) -> pb.McpRequestResult:
        return await hook.check_request(request)

    async def check_response(request: pb.McpResponse, context: object) -> pb.McpResponseResult:
        return await hook.check_response(request)

    return grpc.method_handlers_generic_handler(
        EXT_MCP_SERVICE,
        {
            "CheckRequest": grpc.unary_unary_rpc_method_handler(
                check_request,
                request_deserializer=pb.McpRequest.FromString,
                response_serializer=pb.McpRequestResult.SerializeToString,
            ),
            "CheckResponse": grpc.unary_unary_rpc_method_handler(
                check_response,
                request_deserializer=pb.McpResponse.FromString,
                response_serializer=pb.McpResponseResult.SerializeToString,
            ),
        },
    )
