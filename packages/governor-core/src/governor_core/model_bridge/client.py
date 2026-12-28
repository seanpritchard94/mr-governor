"""The client side of the Bridge: catalog lookup, the call, inline cost metering."""

from __future__ import annotations

import json

from governor_core.model_bridge.endpoint import Endpoint, HttpPost, TransportError
from governor_core.model_bridge.protocol import WireFormatError, WireProtocol
from governor_core.model_catalog import (
    ModelCatalog,
    ModelKind,
    UnknownModelError,
    default_model_catalog,
)
from governor_core.ports.model import ModelError, ModelRequest, ModelResponse
from governor_core.types.cost import Cost

__all__ = ["BridgeModelClient", "ModelCallError"]


class ModelCallError(ModelError):
    """A completion failed: refused before sending, no reply, a non-2xx reply or an unreadable one.

    ``status`` is the HTTP status if a reply came; ``protocol`` names the wire protocol.
    """

    def __init__(self, message: str, *, protocol: str, status: int | None = None) -> None:
        self.protocol = protocol
        self.status = status
        super().__init__(message)


class BridgeModelClient:
    """A ``ModelClient`` over one wire protocol, one endpoint and one transport.

    It refuses a model the catalog cannot price (or that is not a chat model)
    before any request, and meters each reply's cost inline from the catalog
    (CLAUDE.md, Security and Audit). It never retries. Safe to call concurrently.
    ``catalog`` defaults to the core's; a deployment that gives its own must
    give the engine the same one.
    """

    def __init__(
        self,
        protocol: WireProtocol,
        endpoint: Endpoint,
        post: HttpPost,
        *,
        catalog: ModelCatalog | None = None,
    ) -> None:
        self._protocol = protocol
        self._endpoint = endpoint
        self._post = post
        self._catalog = catalog if catalog is not None else default_model_catalog()
        self._url = endpoint.url(protocol.path)

    @property
    def protocol(self) -> WireProtocol:
        return self._protocol

    @property
    def url(self) -> str:
        return self._url

    async def complete(self, request: ModelRequest) -> ModelResponse:
        name = self._protocol.name
        try:
            entry = self._catalog.require(request.model, ModelKind.CHAT)
        except UnknownModelError as exc:
            raise ModelCallError(str(exc), protocol=name) from None
        sent = self._protocol.encode(request, entry.capabilities)
        headers = {**self._endpoint.headers, **self._protocol.headers}
        body = json.dumps(sent.body, separators=(",", ":")).encode()
        try:
            reply = await self._post(self._url, body, headers)
        except TransportError as exc:
            raise ModelCallError(
                f"the {name} call to {self._url} failed: {exc}", protocol=name
            ) from exc
        if reply.status // 100 != 2:
            raise ModelCallError(
                f"the {name} call returned HTTP {reply.status}: "
                f"{self._protocol.error_text(reply.content)}",
                protocol=name,
                status=reply.status,
            )
        try:
            wire = self._protocol.decode(reply.content, sent)
        except WireFormatError as exc:
            raise ModelCallError(
                f"the {name} reply could not be read: {exc}", protocol=name, status=reply.status
            ) from exc
        return ModelResponse(
            message=wire.message,
            stop_reason=wire.stop_reason,
            model=wire.model,
            usage=wire.usage,
            cost=Cost(usd=entry.cost_usd(wire.usage), usage=wire.usage),
        )
