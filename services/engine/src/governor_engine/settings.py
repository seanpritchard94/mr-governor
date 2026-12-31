"""The engine's typed settings (``GOVERNOR_*`` variables, read once by the composition root)."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeFloat,
    PositiveInt,
    field_validator,
)

from governor_core.config import AdapterSelection, GovernorSettings
from governor_core.engine import (
    DEFAULT_MAX_ITERATIONS,
    DIRECTIVE_QUESTION,
    JUSTIFIED_QUESTION,
)
from governor_engine.decision_tokens import DecisionTokenSettings, check_distinct_callers

__all__ = [
    "DecisionSourceSettings",
    "EngineSettings",
    "TlsSettings",
    "TransitionCheckSettings",
    "TransitionQuestionSettings",
]


class TlsSettings(BaseModel):
    """The engine's server certificate, and the CA it trusts for its own calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    certfile: str = Field(min_length=1)
    keyfile: str = Field(min_length=1)
    ca_file: str | None = None


class DecisionSourceSettings(BaseModel):
    """One decision source: its name in the wiring, the exact model it asks, and its adapter.

    ``client`` selects a ``governor.decisions`` adapter (``decisions-api`` or
    ``llm-judge``) with its own options, pointed at the gateway's LLM
    listener; the engine adds ``model`` to the options, so the client asks the
    model the calibration record names. No provider key: the gateway holds it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    client: AdapterSelection


class TransitionQuestionSettings(BaseModel):
    """The question a transition-check use asks and how its answer reads as adverse.

    ``adverse`` is an ``AdverseReading`` label: ``when:false`` for the core's
    predicates, ``options:unsupported,weak`` for a score question such as
    ``data-science.transition-justified@v1``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(pattern=r"^[a-z][a-z0-9_.-]*@v[1-9][0-9]*$")
    adverse: str = "when:false"


class TransitionCheckSettings(BaseModel):
    """The advisory transition check (plan 5.5): its sources and its two questions.

    ``sources`` are asked in order (the decision model, then the LLM judge),
    and ``escalation`` is where an uncertain or refused answer goes: a plain
    client, never a fallback chain of its own (review queue, 5.4 item 20).
    Every source and the escalation need a calibration record for their
    question: the core's (``core_calibration_records()``), plus any in
    ``calibration_dir``, a directory of records that may add to them but not
    redefine one. ``directive`` may be ``None`` to ask only whether the
    transition was justified.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: tuple[DecisionSourceSettings, ...] = Field(min_length=1)
    escalation: DecisionSourceSettings | None = None
    justified: TransitionQuestionSettings = TransitionQuestionSettings(question=JUSTIFIED_QUESTION)
    directive: TransitionQuestionSettings | None = TransitionQuestionSettings(
        question=DIRECTIVE_QUESTION
    )
    calibration_dir: str | None = Field(default=None, min_length=1)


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

    ``transition_check`` turns on the advisory transition check (plan 5.5);
    without it the engine asks nothing after a visit.
    """

    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    tls: TlsSettings | None = None
    worker_url: HttpUrl | None = None
    gateway_mcp_url: HttpUrl | None = None
    tool_catalog: str | None = Field(default=None, min_length=1)
    """The pinned tool catalog file that ``mrg catalog approve`` writes (plan 6.6).

    It approves the image digest each launched tool server starts from and
    every target's tools. Required whenever a domain is configured, and it
    must approve the domain's role tools and tool-server images.
    """
    models: dict[str, str] = Field(default_factory=dict)
    """Model tier to model id, the default binding for every run. It may bind
    tiers only other domains declare: a domain skips those (decision record 0026)."""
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
    decision_tokens: tuple[DecisionTokenSettings, ...] = ()
    """The decision callers' token files, each kept current (plan 6.4): guard-service's
    classifier, and memory-service's triage (plan 5.6).

    A single object is read as a list of one, and ``null`` as none. Each caller and each path may
    appear once. Empty, the engine mints no decision caller's token, and a
    ``decisions-api`` client that reads a ``token_file`` finds none and raises
    ``DecisionRequestError`` (fails closed).
    """

    @field_validator("decision_tokens", mode="before")
    @classmethod
    def _one_or_many(cls, value: object) -> object:
        if value is None:
            return ()
        return [value] if isinstance(value, dict | DecisionTokenSettings) else value

    @field_validator("decision_tokens")
    @classmethod
    def _distinct_callers(
        cls, value: tuple[DecisionTokenSettings, ...]
    ) -> tuple[DecisionTokenSettings, ...]:
        check_distinct_callers(value)
        return value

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

    operator_key_file: str | None = Field(default=None, min_length=1)
    """The operator's key, which every route of the run API requires but health,
    the JWKS, token refresh and the access log (``mrg`` presents it, records 0028
    and 0030). The worker reaches the engine's API but never holds the key.
    Required whenever a domain is configured.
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
    transition_check: TransitionCheckSettings | None = None
