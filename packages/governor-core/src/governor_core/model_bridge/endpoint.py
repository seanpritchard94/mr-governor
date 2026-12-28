"""Where a model call goes, and the injected transport that takes it there."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from pydantic import Field, field_validator

from governor_core.types.base import FrozenModel

__all__ = [
    "CREDENTIAL_HEADERS",
    "Endpoint",
    "HttpPost",
    "HttpReply",
    "ReplySignature",
    "TransportError",
]

CREDENTIAL_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "cookie"}
)
"""Headers an :class:`Endpoint` refuses. A provider key belongs to the gateway's
LLM listener alone (CLAUDE.md, Security and Audit); the phase token that 3.3
adds is sent per call, never as a fixed header."""


class Endpoint(FrozenModel):
    """The LLM gateway's listener: a base URL and fixed, non-secret headers."""

    base_url: str = Field(pattern=r"^https?://[^\s/]+(/\S*)?$")
    """For example ``https://agentgateway:4443``. The protocol appends its path."""
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("headers")
    @classmethod
    def _no_credentials(cls, headers: dict[str, str]) -> dict[str, str]:
        named = sorted(h for h in headers if h.lower() in CREDENTIAL_HEADERS)
        if named:
            raise ValueError(
                f"an endpoint may not carry credential headers {named}: the gateway holds the key"
            )
        return headers

    def url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"


class HttpReply(FrozenModel):
    """A reply as the transport received it: any status, the raw body, the headers.

    Header names are lower case.
    """

    status: int = Field(ge=100, le=599)
    content: bytes = b""
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("headers")
    @classmethod
    def _lower(cls, headers: dict[str, str]) -> dict[str, str]:
        return {name.lower(): value for name, value in headers.items()}


class ReplySignature(FrozenModel):
    """How a gateway words one kind of refusal: a status, an exact body and one header.

    The composition root gives the client the gateway's signatures (the
    gateway adapter holds them), so the core carries no vendor wording.
    """

    status: int = Field(ge=400, le=599)
    body: str = Field(min_length=1)
    """The whole body, surrounding whitespace aside."""
    header: str = Field(min_length=1)
    header_value: str

    def matches(self, reply: HttpReply) -> bool:
        return (
            reply.status == self.status
            and reply.content.decode("utf-8", errors="replace").strip() == self.body
            and reply.headers.get(self.header.lower()) == self.header_value
        )


class TransportError(Exception):
    """No reply arrived: the connection failed or timed out."""


class HttpPost(Protocol):
    """POSTs a body and returns the reply, whatever its status.

    Raises :class:`TransportError` when no reply arrives. It must not retry:
    LLM retries belong to the gateway.
    """

    async def __call__(self, url: str, body: bytes, headers: Mapping[str, str]) -> HttpReply: ...
