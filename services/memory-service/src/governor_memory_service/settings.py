"""memory-service's settings, read once by its composition root (``GOVERNOR_`` variables)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.memory_migration import ReadFrom
from governor_memory_service.triage import TriageSettings

__all__ = ["MemoryServiceSettings", "MigrationSettings", "TlsSettings", "TokenSettings"]


class TlsSettings(BaseModel):
    """The service's certificate (from the compose stack's development CA, plan 1.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)


class TokenSettings(BaseModel):
    """How forwarded tokens are verified: the engine's JWKS and the claims it signs.

    ``audience`` is the MCP gateway's: the token was minted for the gateway,
    which forwards it unchanged (decision record 0001, token forwarding).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    jwks_url: str = Field(pattern=r"^https://")
    issuer: str = Field(min_length=1)
    audience: str = Field(default="mcp-gateway", min_length=1)
    ca_file: str | None = Field(default=None, min_length=1)
    """The CA bundle that verifies the engine; the system store if unset."""


class MigrationSettings(BaseModel):
    """A second store that memory moves to (plan 4.5, Mem0): every write goes to both,
    and the store's existing items are copied over once (``CompositeMemoryStore``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    store: AdapterSelection
    read_from: ReadFrom = ReadFrom.PRIMARY
    """Which store recall reads first; the other answers while it is down."""
    copy_retry_seconds: PositiveFloat = 30.0
    """How long the one-time copy waits after a store was unavailable before it tries again."""


class MemoryServiceSettings(GovernorSettings):
    """``store`` is the ``MemoryStore`` (``governor.memory``, the filesystem store in
    compose); ``migrate_to``, when set, a second store to write to as well (Mem0);
    ``guard`` redacts every write (``governor.guard``, Presidio). The
    guard fails closed, so the service does not start without it.

    ``triage`` turns on memory triage (plan 5.6): each redacted write is
    asked whether it is durable and specific, and stored or dropped. Without
    it every redacted write is stored. ``classifier`` is G5's second step
    (plan 6.5): a ``governor.guard`` adapter, in the reference stack
    guard-service's (``guard-service``, over HTTPS), that screens the redacted
    content for poisoning before triage. It is required (a guard port has no
    off mode), and it fails closed: a write it blocks is refused, and one it
    cannot screen is refused too, so the outbox retries.
    ``monitor`` (``governor.monitor``)
    records each write's span and triage's ``DECISION`` spans, the data that
    calibrates triage."""

    store: AdapterSelection
    migrate_to: MigrationSettings | None = None
    guard: AdapterSelection = AdapterSelection(adapter="presidio")
    classifier: AdapterSelection
    triage: TriageSettings | None = None
    monitor: AdapterSelection = AdapterSelection(adapter="none")
    tokens: TokenSettings
    host: str = "0.0.0.0"  # a container listens on all interfaces
    port: PositiveInt = 8443
    mcp_path: str = Field(default="/mcp", pattern=r"^/[A-Za-z0-9/_-]*$")
    tls: TlsSettings | None = None
    """Serve HTTPS with this certificate. Without it the service serves plain HTTP,
    for tests only: every hop in compose is HTTPS."""
