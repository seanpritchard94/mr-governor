"""The engine's tokens: phase tokens and their refresh, the engine token and
the catalog token (architecture 7.1, plan 2.1).

The ``CredentialIssuer`` signs what it is asked to; this module decides what
to ask for and when.

- **Phase tokens.** One per phase visit, with the visit's role, ``deny``
  overlay and ``mem_scope``, living ``ttl`` (minutes) and never past the
  visit's deadline. :meth:`VisitTokens.open` mints the first;
  :meth:`VisitTokens.refresh` renews one only while its visit is open, before
  the visit's deadline, and within the visit's budget as the gateway recorded
  it (the ``CallLog`` tally for the token's ``sub``, never what the worker
  reports). Job-status polls are not counted (:func:`spend_of`).
  :meth:`VisitTokens.close` stops refresh when the visit ends, so its last
  token dies within its lifetime.
- **The engine token.** One per run, for the control-plane tools. It is
  minted before preflight finds the memory scope, so it carries none.
- **Memory tokens.** The engine's memory calls (priming at phase start, and
  each outbox delivery) each use a short-lived engine token minted for that
  use, with the engine's ``sub``, the engine role and the memory scope
  (:meth:`VisitTokens.memory_token`, decision record 0018 item 5).
- **The catalog token.** The ``catalog`` role, living seconds, held only by
  the engine to list tools (architecture 6.6, 7.2), never sent to a worker.
- **Probe tokens.** For the launcher's readiness probe (plan 2.3): the run's
  engine token, which its endpoint must accept, and a ``catalog`` token for a
  run that does not exist, which it must refuse (:meth:`VisitTokens.probe`).

A refresh request presents the token it renews. The engine knows every
token it minted for an open visit, so it recognises the token by a hash of
its text and needs no signature check of its own; a token it did not mint,
or one that has expired, cannot be renewed.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from pydantic import AwareDatetime, SecretStr

from governor_core.budget import BudgetDimension, BudgetLedger, utc_now
from governor_core.lifecycle.schema import Budgets
from governor_core.policy.model import CATALOG_ROLE
from governor_core.policy.names import QualifiedTool
from governor_core.ports.call_log import CallLog, spend_of
from governor_core.ports.credentials import CredentialIssuer, IssuedToken, TokenRequest
from governor_core.ports.launcher import ProbeTokens
from governor_core.types.base import FrozenModel

__all__ = [
    "CATALOG_TOKEN_TTL",
    "DECISION_AUDIENCE",
    "ENGINE_AUDIENCE",
    "MEMORY_TOKEN_TTL",
    "PHASE_AUDIENCE",
    "PROBE_TOKEN_TTL",
    "RefreshRefusal",
    "TokenRefreshError",
    "TokenRefreshResponse",
    "VisitTokens",
    "catalog_sub",
    "is_catalog_sub",
    "decision_caller_sub",
    "engine_sub",
    "engine_subject",
    "is_engine_sub",
    "phase_sub",
]

PHASE_AUDIENCE = ("mcp-gateway", "llm-gateway")
"""A phase token reaches both gateway listeners."""
ENGINE_AUDIENCE = ("mcp-gateway",)
"""The engine makes no model calls of its own (decision questions go through 7.3's client)."""
DECISION_AUDIENCE = ("llm-gateway",)
"""A decision caller's token (guard-service's, plan 6.4) reaches the LLM listener only."""
CATALOG_TOKEN_TTL = timedelta(seconds=30)
MEMORY_TOKEN_TTL = timedelta(minutes=2)
"""One memory use: a priming recall, or one batch of outbox deliveries."""
PROBE_TOKEN_TTL = timedelta(minutes=10)
"""Long enough for a launch's health wait and readiness probe (minutes, not seconds)."""


def phase_sub(run_id: str, visit: int) -> str:
    """The token subject of run ``run_id``'s phase visit ``visit``."""
    return f"{run_id}/phase-{visit}"


def engine_sub(run_id: str) -> str:
    """The token subject of run ``run_id``'s engine tokens. memory-service accepts writes only from it."""
    return f"{run_id}/engine"


def catalog_sub(run_id: str) -> str:
    """The token subject of run ``run_id``'s catalog tokens."""
    return f"{run_id}/catalog"


def is_engine_sub(sub: str) -> bool:
    """Whether ``sub`` is a run's engine token subject (:func:`engine_sub`)."""
    return _tail(sub) == "engine"


def is_catalog_sub(sub: str) -> bool:
    """Whether ``sub`` is a catalog token's subject (:func:`catalog_sub`)."""
    return _tail(sub) == "catalog"


def _tail(sub: str) -> str | None:
    run_id, slash, tail = sub.rpartition("/")
    return tail if slash and run_id else None


def decision_caller_sub(caller: str) -> str:
    """The token subject of a service that asks decision models through the gateway."""
    return f"{caller}/decisions"


def engine_subject(run_id: str) -> str:
    """The ``sub`` of a run's engine tokens. memory-service accepts writes only from it."""
    return engine_sub(run_id)


class RefreshRefusal(StrEnum):
    """Why a refresh was refused."""

    UNKNOWN_TOKEN = "unknown_token"
    """Not a phase token this engine minted (or one long expired and forgotten)."""
    EXPIRED = "expired"
    VISIT_CLOSED = "visit_closed"
    DEADLINE_PASSED = "deadline_passed"
    BUDGET_SPENT = "budget_spent"


class TokenRefreshError(Exception):
    """The engine will not renew the token. ``dimension`` names a spent budget."""

    def __init__(self, reason: RefreshRefusal, dimension: BudgetDimension | None = None) -> None:
        self.reason = reason
        self.dimension = dimension
        detail = f" ({dimension.value})" if dimension is not None else ""
        super().__init__(f"token refresh refused: {reason.value}{detail}")


class TokenRefreshResponse(FrozenModel):
    """The refresh endpoint's reply: the new token and when it expires."""

    token: SecretStr
    expires_at: AwareDatetime

    def to_wire(self) -> str:
        """The reply as JSON, token included (a plain dump masks it)."""
        return json.dumps(
            {"token": self.token.get_secret_value(), "expires_at": self.expires_at.isoformat()}
        )


def _digest(token: SecretStr) -> str:
    return hashlib.sha256(token.get_secret_value().encode()).hexdigest()


@dataclass(slots=True)
class _Visit:
    request: TokenRequest
    """The visit's claims; ``ttl`` is the token lifetime before the deadline caps it."""
    deadline: datetime | None
    budgets: Budgets
    open: bool = True


@dataclass(slots=True)
class _Minted:
    sub: str
    expires_at: datetime


@dataclass(slots=True)
class VisitTokens:
    """Mints and renews the engine's tokens. ``ttl`` is a phase token's lifetime."""

    issuer: CredentialIssuer
    call_log: CallLog
    ttl: timedelta = timedelta(minutes=5)
    clock: Callable[[], datetime] = utc_now
    _visits: dict[str, _Visit] = field(default_factory=dict)
    _minted: dict[str, _Minted] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ttl <= timedelta(0):
            raise ValueError("a phase token's ttl must be positive")

    # ----- phase tokens ------------------------------------------------------------

    async def open(
        self,
        *,
        run_id: str,
        sub: str,
        role: str,
        deny: frozenset[QualifiedTool],
        mem_scope: str | None,
        deadline: datetime | None,
        budgets: Budgets,
        models: frozenset[str] = frozenset(),
    ) -> IssuedToken:
        """Open a phase visit's refresh window and mint its first token.

        ``models`` are the model ids the visit may call (its phase's bound
        model), which the LLM listener checks (plan 3.3).
        """
        self._forget_expired(self.clock())
        if sub in self._visits:
            raise ValueError(f"visit {sub} is already open")
        visit = _Visit(
            request=TokenRequest(
                run_id=run_id,
                sub=sub,
                role=role,
                deny=deny,
                mem_scope=mem_scope,
                audience=PHASE_AUDIENCE,
                ttl=self.ttl,
                models=models,
            ),
            deadline=deadline,
            budgets=budgets,
        )
        token = await self._mint_for(visit)
        self._visits[sub] = visit
        return token

    async def refresh(self, token: SecretStr) -> IssuedToken:
        """A new token for the open visit ``token`` belongs to.

        Raises :class:`TokenRefreshError` unless the token is one this engine
        minted for a phase visit and has not expired, the visit is open and
        before its deadline, and the gateway's record of the visit's calls
        leaves budget.
        """
        now = self.clock()
        self._forget_expired(now)
        minted = self._minted.get(_digest(token))
        if minted is None:
            raise TokenRefreshError(RefreshRefusal.UNKNOWN_TOKEN)
        if now >= minted.expires_at:
            raise TokenRefreshError(RefreshRefusal.EXPIRED)
        visit = self._visits.get(minted.sub)
        if visit is None or not visit.open:
            raise TokenRefreshError(RefreshRefusal.VISIT_CLOSED)
        ledger = BudgetLedger(visit.budgets, deadline=visit.deadline, clock=self.clock)
        ledger.charge(spend_of(await self.call_log.records(minted.sub)))
        spent = ledger.exhausted()
        if spent is BudgetDimension.DEADLINE:
            raise TokenRefreshError(RefreshRefusal.DEADLINE_PASSED)
        if spent is not None:
            raise TokenRefreshError(RefreshRefusal.BUDGET_SPENT, spent)
        renewed = await self._mint_for(visit)
        if not visit.open:
            # The visit closed while the call log was read or the token signed.
            raise TokenRefreshError(RefreshRefusal.VISIT_CLOSED)
        return renewed

    def close(self, sub: str) -> None:
        """Stop refreshing visit ``sub``'s tokens. Closing twice is harmless."""
        visit = self._visits.pop(sub, None)
        if visit is not None:
            visit.open = False

    def close_run(self, run_id: str) -> None:
        """Close every visit of run ``run_id`` that is still open, however the run ended."""
        for sub in [s for s, v in self._visits.items() if v.request.run_id == run_id]:
            self.close(sub)

    def is_open(self, sub: str) -> bool:
        visit = self._visits.get(sub)
        return visit is not None and visit.open

    async def _mint_for(self, visit: _Visit) -> IssuedToken:
        now = self.clock()
        ttl = visit.request.ttl
        if visit.deadline is not None:
            remaining = visit.deadline - now
            if remaining <= timedelta(0):
                raise TokenRefreshError(RefreshRefusal.DEADLINE_PASSED)
            ttl = min(ttl, remaining)
        token = await self.issuer.mint(visit.request.model_copy(update={"ttl": ttl}))
        self._minted[_digest(token.token)] = _Minted(sub=token.sub, expires_at=token.expires_at)
        return token

    def _forget_expired(self, now: datetime) -> None:
        for digest in [d for d, m in self._minted.items() if m.expires_at <= now - self.ttl]:
            del self._minted[digest]

    # ----- the engine's own tokens -------------------------------------------------

    async def engine_token(
        self, *, run_id: str, role: str, mem_scope: str | None, ttl: timedelta
    ) -> IssuedToken:
        """The run's engine token, for control-plane tools and memory."""
        return await self.issuer.mint(
            TokenRequest(
                run_id=run_id,
                sub=engine_sub(run_id),
                role=role,
                mem_scope=mem_scope,
                audience=ENGINE_AUDIENCE,
                ttl=ttl,
            )
        )

    async def memory_token(
        self, *, run_id: str, role: str, mem_scope: str, ttl: timedelta = MEMORY_TOKEN_TTL
    ) -> IssuedToken:
        """A short-lived engine token for one memory use, scoped to ``mem_scope``.

        memory-service takes the scope from it and accepts a write only from
        the run's engine ``sub`` (decision record 0018). It lives minutes, so
        the outbox mints one per delivery batch, also after the run has ended.
        """
        return await self.issuer.mint(
            TokenRequest(
                run_id=run_id,
                sub=engine_sub(run_id),
                role=role,
                mem_scope=mem_scope,
                audience=ENGINE_AUDIENCE,
                ttl=ttl,
            )
        )

    async def catalog_token(self, *, run_id: str) -> IssuedToken:
        """A token with the ``catalog`` role that lives seconds, to list tools.

        Only the engine holds it; it is never put in a ``PhaseSpec``.
        """
        return await self.issuer.mint(
            TokenRequest(
                run_id=run_id,
                sub=catalog_sub(run_id),
                role=CATALOG_ROLE,
                audience=ENGINE_AUDIENCE,
                ttl=CATALOG_TOKEN_TTL,
            )
        )

    async def probe(self, own: IssuedToken) -> ProbeTokens:
        """Tokens for a launch's readiness probe on ``own``'s run (plan 2.3).

        ``own`` is the run's engine token, which the run's endpoint must serve.
        The foreign token has the ``catalog`` role, which may call no tool,
        for a fresh run id that names no run, so the binding must refuse it
        on every run's endpoint. Only the engine and its launcher hold either.
        """
        nobody = f"mrg-probe-{secrets.token_hex(16)}"
        foreign = await self.issuer.mint(
            TokenRequest(
                run_id=nobody,
                sub=catalog_sub(nobody),
                role=CATALOG_ROLE,
                audience=ENGINE_AUDIENCE,
                ttl=PROBE_TOKEN_TTL,
            )
        )
        return ProbeTokens(own=own.token, foreign=foreign.token)
