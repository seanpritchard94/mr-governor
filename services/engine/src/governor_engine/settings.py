"""The engine's typed settings (``GOVERNOR_*`` variables, read once by the composition root)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, NonNegativeFloat, PositiveInt

from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.engine import DEFAULT_MAX_ITERATIONS
from governor_core.ports.launcher import ImageRef

__all__ = ["EngineSettings", "TlsSettings"]


class TlsSettings(BaseModel):
    """The engine's server certificate, and the CA it trusts for its own calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)
    ca_file: str | None = None


class EngineSettings(GovernorSettings):
    """Everything the engine container is configured with.

    ``domain`` selects the domain pack (from the ``governor.domain`` entry
    points); without one the engine serves its health check only. The
    other selections default to the in-tree stubs, so a bare engine needs no
    Docker daemon or volume. The compose stack (1.7) selects ``fs`` for the
    run store and ``docker`` for the launcher (both installed with the engine,
    from 1.9) and ``local`` for the credential issuer
    (``governor-identity-local``, from 2.1) and ``agentgateway`` for the call
    log (``GOVERNOR_CALL_LOG``, from 2.4: the gateway's streamed access log,
    ``access_log_key_file``, deduplicated and kept in a file). The default
    call log is the in-memory one. Tool sessions default
    to MCP streamable HTTP (``governor-runtime``).

    ``public_url`` is the engine's address as the worker reaches it; phase
    specs name its refresh endpoint, so without it phase tokens are not
    renewable. ``token_ttl_seconds`` is a phase token's lifetime, and
    ``engine_token_ttl_seconds`` the engine token's.
    """

    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    tls: TlsSettings | None = None
    worker_url: HttpUrl | None = None
    gateway_mcp_url: HttpUrl | None = None
    images: dict[str, ImageRef] = Field(default_factory=dict)
    """The image each launched tool server starts from, by target."""
    models: dict[str, str] = Field(default_factory=dict)
    """Model tier to model id, the default binding for every run."""
    model_catalog: str | None = Field(default=None, min_length=1)
    """A model catalog file (``governor_core.model_catalog``) in place of the core's default.

    The catalog is the only price list: preflight rejects a run whose tiers
    bind a model it cannot price. The worker's model adapter must read the
    same catalog, or a model priced here is refused there.
    """
    public_url: HttpUrl | None = None
    max_iterations: PositiveInt = DEFAULT_MAX_ITERATIONS
    token_ttl_seconds: PositiveInt = 300
    engine_token_ttl_seconds: PositiveInt = 12 * 3600
    access_log_key_file: str | None = Field(default=None, min_length=1)
    """The key the gateway's access-log export presents (plan 2.3).

    With it the engine serves ``POST /v1/logs``, takes the gateway's OTLP
    export of its access log and appends each tool call to the call log,
    which must then accept appends (``CallLogWriter``). Without it the
    endpoint is not served.
    """

    outbox_path: str | None = Field(default=None, min_length=1)
    """The memory outbox's SQLite file, on the engine's own volume (plan 4.3).

    With it, the facts the domain's memory policy distills are stored there
    and delivered to memory-service on ``gateway_mcp_url`` (the gateway's
    shared ``/mcp`` endpoint), which must then be set. Without it the engine
    still primes each phase from memory, but writes nothing.
    """

    audit_settle_seconds: NonNegativeFloat = 15.0
    """How long the audit waits at the end of a run for the gateway's last access-log export.

    The gateway exports its log in batches; a flush reads the call log again
    while a worker event has no gateway record, for up to this long.
    """

    domain: AdapterSelection | None = None
    run_store: AdapterSelection = AdapterSelection(adapter="memory")
    launcher: AdapterSelection = AdapterSelection(adapter="stub")
    credential_issuer: AdapterSelection = AdapterSelection(adapter="stub")
    call_log: AdapterSelection = AdapterSelection(adapter="memory")
    tool_sessions: AdapterSelection = AdapterSelection(adapter="mcp")
    monitor: AdapterSelection = AdapterSelection(adapter="none")
