"""An in-process MCP transport that still puts every message through JSON.

The MCP SDK's in-memory transport passes message objects between client and
server, so a value that would not survive JSON (a non-string key, a Python
object in structured content) could slip through a test and fail only over
HTTP. This transport serializes each message to JSON text and parses it
back, the way the stdio and HTTP transports do, in both directions.
"""

from __future__ import annotations

import contextvars
from types import TracebackType
from typing import Any, Self

import anyio
from mcp.client._memory import InMemoryTransport
from mcp.client._transport import ReadStream, TransportStreams, WriteStream
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp.shared.message import SessionMessage
from mcp.types import jsonrpc_message_adapter

__all__ = ["WireTransport", "through_json"]


def through_json(message: SessionMessage) -> SessionMessage:
    """``message`` after a round trip through its JSON wire form."""
    # The same calls the SDK's stdio transport makes on each side.
    text = message.message.model_dump_json(by_alias=True, exclude_unset=True)
    parsed = jsonrpc_message_adapter.validate_json(text, by_name=False)
    return SessionMessage(parsed, message.metadata)


class _JsonReadStream:
    def __init__(self, inner: ReadStream[SessionMessage | Exception]) -> None:
        self._inner = inner

    @property
    def last_context(self) -> contextvars.Context | None:
        # The SDK reads the sender's context from here when the stream has one.
        context: contextvars.Context | None = getattr(self._inner, "last_context", None)
        return context

    async def receive(self) -> SessionMessage | Exception:
        item = await self._inner.receive()
        return item if isinstance(item, Exception) else through_json(item)

    async def aclose(self) -> None:
        await self._inner.aclose()

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> SessionMessage | Exception:
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class _JsonWriteStream:
    def __init__(self, inner: WriteStream[SessionMessage]) -> None:
        self._inner = inner

    async def send(self, item: SessionMessage, /) -> None:
        await self._inner.send(through_json(item))

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


class WireTransport:
    """Runs ``server`` in process and talks to it in JSON-RPC over memory streams.

    It wraps the SDK's ``InMemoryTransport`` (from a private module: the SDK
    documents it as the transport for testing, and it owns the server's
    start-up and shutdown), adding the JSON round trip on the client side.
    """

    # Any: Server is generic in its lifespan state, which a gateway does not use.
    def __init__(self, server: Server[Any] | MCPServer) -> None:
        self._inner = InMemoryTransport(server)

    async def __aenter__(self) -> TransportStreams:
        read, write = await self._inner.__aenter__()
        return _JsonReadStream(read), _JsonWriteStream(write)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self._inner.__aexit__(exc_type, exc_val, exc_tb)
