"""guard-service's typed settings (``GOVERNOR_*`` variables, read once by the composition root)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.guard_chain import GuardMode
from governor_core.ports.guard import GuardPoint

__all__ = [
    "DecisionSettings",
    "DecisionSourceSettings",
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


class DecisionSourceSettings(_Settings):
    """One decision source: its name in the wiring, the exact model it asks, and its adapter.

    ``client`` selects a ``governor.decisions`` adapter (``decisions-api``
    through the gateway's ``/v1/decisions`` route, or ``llm-judge`` through its
    LLM listener) with its own options. The root adds ``model`` to them, so the
    client asks the model the calibration record names. No provider key: the
    gateway holds it.
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_.-]*$")
    model: str = Field(min_length=1)
    client: AdapterSelection


class DecisionSettings(_Settings):
    """The decision sources that classifier guards ask (plan 6.3).

    ``sources`` are asked in order, through 5.2's fallback chain: the
    decision model (Jev), then the LLM judge. ``escalation`` is where an
    uncertain or refused answer goes, normally the same judge, as a plain
    client (review queue, 5.4 item 20). Every source and the escalation need
    a calibration record for each guard's question: the core's
    (``core_calibration_records()``), plus any in ``calibration_dir``, which
    may add records but not redefine one. Guards fail closed: a guard whose
    sources cannot answer blocks.
    """

    sources: tuple[DecisionSourceSettings, ...] = Field(min_length=1)
    escalation: DecisionSourceSettings | None = None
    calibration_dir: str | None = Field(default=None, min_length=1)


class GuardServiceSettings(GovernorSettings):
    """Everything guard-service is configured with.

    ``chains`` maps each guard point the service serves to its links, cheap to
    expensive. A request that needs a point with no chain is refused, so a
    deployment configures every point its gateway routes here. ``budget_seconds``
    is the latency budget of one screening (one guard point's items, or at the
    webhook every point's at once, across every item). The MCP hook screens a
    tool result at G1 and then G2, one budget each, so its worst case is two
    budgets, so a deployment keeps it under half the gateway's 10 s hook timeout
    (agentgateway's default; record 0002), or the gateway refuses slow results
    (failing closed). Tests may set more.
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
    """Where the ``GUARD`` spans and their verdict events go (Phoenix in compose, plan 6.4)."""
    tool_catalog: str | None = Field(default=None, min_length=1)
    """The pinned tool catalog (``mrg catalog approve``'s file, plan 6.6). Every
    ``tools/list`` the gateway's MCP hook sends, but the engine's own, is compared
    with it (G7, plan 6.4), and one that differs is refused. G7 has no off mode:
    unset, every such listing is refused."""
