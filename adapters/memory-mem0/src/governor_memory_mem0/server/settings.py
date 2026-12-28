"""The Mem0 server's settings (``GOVERNOR_`` variables), read once at start-up."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from governor_core.config import GovernorSettings

__all__ = ["DEFAULT_EMBEDDER", "Mem0ServerSettings", "TlsSettings"]

DEFAULT_EMBEDDER = "BAAI/bge-small-en-v1.5"
"""FastEmbed's default English model: 384 dimensions, about 70 MB."""


class TlsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)


class Mem0ServerSettings(GovernorSettings):
    """``data_dir`` holds Qdrant's files and Mem0's history (a volume in compose)."""

    data_dir: str = Field(default="/data", min_length=1)
    collection: str = Field(default="governor", pattern=r"^[A-Za-z0-9_-]+$")
    embedder_model: str = Field(default=DEFAULT_EMBEDDER, min_length=1)
    embedding_dims: PositiveInt = 384
    """Must match ``embedder_model``; Qdrant's collection is made with it."""
    host: str = "0.0.0.0"  # a container listens on all interfaces
    port: PositiveInt = 8443
    tls: TlsSettings | None = None
    """Serve HTTPS with this certificate. Without it the server serves plain HTTP,
    for tests only: every hop in compose is HTTPS."""
