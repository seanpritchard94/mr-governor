"""guard-service's typed settings (``GOVERNOR_*`` variables, read once by the composition root)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.guard_chain import GuardMode
from governor_core.ports.guard import GuardPoint

__all__ = [
    "DecisionSettings",
    "GuardLinkSettings",
    "GuardServiceSettings",
    "ProvenanceSettings",
    "TlsSettings",
]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TlsSettings(_Settings):
    """The service's certificate; the webhook and the gRPC hook both serve it."""

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)


class GuardLinkSettings(_Settings):
    """One link of a chain: which guard adapter, and what identifies its verdicts.

    ``name`` labels the link in verdicts and logs and keys its cached verdicts
    with ``version`` and ``calibration``. ``mode`` starts at ``shadow`` for
    every new guard (architecture 7.6, "Rollout").
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_.-]*$")
    guard: AdapterSelection
    version: str = Field(default="1", min_length=1)
    calibration: str | None = Field(default=None, min_length=1)
    mode: GuardMode = GuardMode.SHADOW
    timeout_seconds: PositiveFloat = 1.0
    cacheable: bool = True


class ProvenanceSettings(_Settings):
    max_ttl_seconds: PositiveFloat = 24 * 3600.0
    """The longest a visit's registration lives without being released."""
    max_subs: PositiveInt = 10_000
    min_section_chars: PositiveInt = 32
    """Shorter sections are not registered, so they are screened (``provenance``)."""
    assistant_turns_per_sub: PositiveInt = 4096


class DecisionSettings(_Settings):
    """The decision client that classifier and judge guards call (plan 6.3).

    ``primary`` is a ``governor.decisions`` adapter (``decisions-api``, through
    the gateway's ``/v1/decisions`` route) and ``judge`` an optional fallback
    (``llm-judge``). The chain fails closed: a guard that gets no answer blocks.
    """

    primary: AdapterSelection
    judge: AdapterSelection | None = None


class GuardServiceSettings(GovernorSettings):
    """Everything guard-service is configured with.

    ``chains`` maps each guard point the service serves to its links, cheap to
    expensive. A request that needs a point with no chain is refused, so a
    deployment configures every point its gateway routes here. ``budget_seconds``
    is one request's total latency budget, across every item and chain.
    """

    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    grpc_port: int = Field(default=9443, ge=1, le=65535)
    """The MCP guardrail hook (gRPC ``ExtMcp``); TLS when ``tls`` is set."""
    tls: TlsSettings | None = None
    chains: dict[GuardPoint, tuple[GuardLinkSettings, ...]] = Field(default_factory=dict)
    budget_seconds: PositiveFloat = 2.0
    cache_entries: PositiveInt = 100_000
    provenance: ProvenanceSettings = ProvenanceSettings()
    decisions: DecisionSettings | None = None
    monitor: AdapterSelection = AdapterSelection(adapter="none")
