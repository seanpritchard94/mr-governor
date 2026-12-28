"""The worker's settings, read once by its composition root (``GOVERNOR_`` variables)."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from governor_core.config import AdapterSelection, GovernorSettings

__all__ = [
    "AgentWorkerSettings",
    "ModelResilience",
    "PydanticAIRuntimeSettings",
    "ReferenceRuntimeSettings",
    "RuntimeSettings",
    "TlsSettings",
]


class TlsSettings(BaseModel):
    """The worker's server certificate (from the compose stack's development CA, plan 1.7)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)


class ModelResilience(BaseModel):
    """The decorators the worker wraps its ``ModelClient`` in (plan 3.5).

    No retry: retries and failover belong to the gateway's LLM listener. The
    budget breaker takes its limits from each visit's spec, not from here.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    timeout_seconds: PositiveFloat = 300.0
    """The longest one model call may take, end to end, before it is cancelled.
    The visit's deadline still bounds every call too."""
    breaker_failures: PositiveInt = 5
    """Consecutive failed model calls (timeouts included) that open the breaker."""
    breaker_reset_seconds: PositiveFloat = 30.0
    """How long the breaker stays open before it lets one trial call through."""


class ReferenceRuntimeSettings(BaseModel):
    """The reference runtime (plan 1.5). Its model is the ``model`` adapter selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["reference"] = "reference"


class PydanticAIRuntimeSettings(BaseModel):
    """The Pydantic AI runtime (plan 7.1, decision record 0016).

    It builds its own model client per visit (Pydantic AI's Anthropic model),
    so it takes the LLM listener's address here and no ``model`` selection.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pydantic-ai"]
    llm_url: HttpUrl
    """The gateway's LLM listener (Anthropic Messages wire)."""
    llm_ca_bundle: str | None = Field(default=None, min_length=1)
    """The CA bundle that verifies the LLM listener; the system store if unset."""
    model_catalog: str | None = Field(default=None, min_length=1)
    """A model catalog file in place of the core's default: the one the engine reads."""


type RuntimeSettings = Annotated[
    ReferenceRuntimeSettings | PydanticAIRuntimeSettings, Field(discriminator="kind")
]


class AgentWorkerSettings(GovernorSettings):
    """``runtime`` selects the ``AgentRuntime`` (``GOVERNOR_RUNTIME``, the reference
    runtime by default). ``model`` is the reference runtime's ``ModelClient``
    adapter, pointed at the gateway's LLM listener (for example
    ``{"adapter": "anthropic", "options": {"base_url": ...}}``); the Pydantic AI
    runtime takes the listener's address in its own settings instead, and
    ignores ``model`` (the image sets a default for the reference runtime;
    the worker logs a warning).
    ``domain`` is the domain pack whose gates the worker runs; without one the
    worker runs the core's gates only. The worker holds no provider key and no
    signing key: its only credential is each visit's phase token.
    """

    runtime: RuntimeSettings = ReferenceRuntimeSettings()
    model: AdapterSelection | None = None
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
    model_resilience: ModelResilience = ModelResilience()
    """Timeout and circuit breaker on the model (``GOVERNOR_MODEL_RESILIENCE__*``)."""
    max_tokens: PositiveInt = 4096
    success_trigger: str = Field(default="success", pattern=r"^[a-z][a-z0-9_]*$")
    """The success trigger when no domain is configured (the lifecycle's otherwise)."""
    finished_runs_kept: PositiveInt = 100
    """How many finished phase runs the worker keeps for status reads."""

    @model_validator(mode="after")
    def _model_matches_runtime(self) -> Self:
        if isinstance(self.runtime, ReferenceRuntimeSettings) and self.model is None:
            raise ValueError("the reference runtime needs a model adapter (GOVERNOR_MODEL)")
        return self
