"""The engine's typed settings (``GOVERNOR_*`` variables, read once by the composition root)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, PositiveInt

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
    (``governor-identity-local``, from 2.1). The call log stays the in-memory
    stub until the gateway's access-log adapter (2.4). Tool sessions default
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
    guard_service_url: HttpUrl | None = None
    """guard-service, where each visit registers its instruction sections (plan 6.1).

    Unset, nothing is registered and guard-service screens every section.
    Verified against ``tls.ca_file`` like the engine's other calls.
    """
    output_guard: AdapterSelection | None = None
    """G6 (plan 6.5): the ``governor.guard`` adapter that screens each run's report and
    artifacts as the domain's output guard says, in the stack guard-service's G6 chain
    (``guard-service``, over HTTPS). Required when ``domain`` is set: the engine refuses
    to start without it (a guard port has no off mode)."""
    max_iterations: PositiveInt = DEFAULT_MAX_ITERATIONS
    token_ttl_seconds: PositiveInt = 300
    engine_token_ttl_seconds: PositiveInt = 12 * 3600

    domain: AdapterSelection | None = None
    run_store: AdapterSelection = AdapterSelection(adapter="memory")
    launcher: AdapterSelection = AdapterSelection(adapter="stub")
    credential_issuer: AdapterSelection = AdapterSelection(adapter="stub")
    call_log: AdapterSelection = AdapterSelection(adapter="memory")
    tool_sessions: AdapterSelection = AdapterSelection(adapter="mcp")
    monitor: AdapterSelection = AdapterSelection(adapter="none")
