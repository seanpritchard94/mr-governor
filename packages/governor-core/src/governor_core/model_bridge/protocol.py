"""The ``WireProtocol`` side of the Bridge: pure translation, no I/O."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from governor_core.model_bridge.names import ToolNames
from governor_core.model_catalog import ModelCapabilities
from governor_core.ports.model import ModelRequest, StopReason
from governor_core.types.base import FrozenModel
from governor_core.types.cost import Usage
from governor_core.types.json import JsonObject
from governor_core.types.messages import Message

__all__ = ["WireFormatError", "WireProtocol", "WireReply", "WireRequest"]


@dataclass(frozen=True, slots=True)
class WireRequest:
    """One encoded request: the body to send and what decoding its reply needs."""

    body: JsonObject
    names: ToolNames
    """The request's tool-name map, which reading the reply's tool calls needs."""


class WireReply(FrozenModel):
    """A decoded reply, before the client prices it."""

    message: Message
    stop_reason: StopReason
    model: str
    usage: Usage = Usage()


class WireFormatError(ValueError):
    """The reply could not be read as the protocol's response, or held something unusable."""


class WireProtocol(Protocol):
    """Translates canonical requests to one vendor wire format and its replies back.

    Implementations hold no state between calls and do no I/O, so one
    instance serves concurrent calls. ``encode`` receives the model's catalog
    capabilities so it sends cache markers and thinking settings only where
    the model accepts them.
    """

    @property
    def name(self) -> str:
        """The protocol's name, for errors and logs (``anthropic-messages``)."""
        ...

    @property
    def path(self) -> str:
        """The path the request is POSTed to, below the endpoint's base URL."""
        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """Fixed headers the protocol needs (a version header, the content type)."""
        ...

    def encode(self, request: ModelRequest, capabilities: ModelCapabilities) -> WireRequest: ...

    def decode(self, content: bytes, sent: WireRequest) -> WireReply:
        """Read a 2xx reply. Raises :class:`WireFormatError` if it cannot."""
        ...

    def error_text(self, content: bytes) -> str:
        """A short message from a non-2xx reply's body, for the raised error."""
        ...
