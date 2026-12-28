"""The worker's settings, read once by its composition root (``GOVERNOR_`` variables)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from governor_core.config import AdapterSelection, GovernorSettings

__all__ = ["AgentWorkerSettings", "TlsSettings"]


class TlsSettings(BaseModel):
    """The worker's server certificate (from the compose stack's development CA, plan 1.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)


class AgentWorkerSettings(GovernorSettings):
    """``model`` is the ``ModelClient`` adapter, pointed at the gateway's LLM listener
    (for example ``{"adapter": "anthropic", "options": {"base_url": ...}}``).
    ``domain`` is the domain pack whose gates the worker runs; without one the
    worker runs the core's gates only. The worker holds no provider key and no
    signing key: its only credential is each visit's phase token.
    """

    model: AdapterSelection
    domain: AdapterSelection | None = None
    monitor: AdapterSelection = AdapterSelection(adapter="none")
    """The ``Monitor`` the worker's tool spans go to; the null monitor by default."""
    host: str = "0.0.0.0"  # a container listens on all interfaces
    port: PositiveInt = 8080
    tls: TlsSettings | None = None
    """Serve HTTPS with this certificate. Without it the worker serves plain HTTP,
    for tests and local runs only: every hop in compose is HTTPS."""
    gateway_ca_bundle: str | None = Field(default=None, min_length=1)
    """The CA bundle that verifies the MCP gateway; the system store if unset."""
    engine_ca_bundle: str | None = Field(default=None, min_length=1)
    """The CA bundle that verifies the engine's token refresh endpoint; the
    gateway's if unset."""
    max_tokens: PositiveInt = 4096
    success_trigger: str = Field(default="success", pattern=r"^[a-z][a-z0-9_]*$")
    """The success trigger when no domain is configured (the lifecycle's otherwise)."""
    finished_runs_kept: PositiveInt = 100
    """How many finished phase runs the worker keeps for status reads."""
