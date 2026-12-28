"""The classifier guard: a decision-model question per item, with the judge behind it (plan 6.3).

A :class:`DecisionGuard` asks one question of the item it screens (G1
``guard.injection``, G3 ``guard.secret-disclosure``, G4 ``guard.risky-call``)
through a :class:`~governor_core.decisions.DecisionUse`, so 5.4's machinery
decides, never this module:

- the use's sources are 5.2's fallback chain (the decision model through the
  gateway's ``/v1/decisions`` route, then the LLM judge);
- each answer is read against the calibration record of the model that gave
  it, and the uncertain band and refusals escalate to the judge
  (:func:`guard_policy`);
- the calibration gate runs when the guard is built: an enforcing guard can
  block, so its every source needs a ``calibrated`` record, while a shadow one
  may run on a provisional record and collect the data for a real one;
- each call is a ``decision.<use>`` span.

**What the chain sees.** The guard returns the verdict its policy would act
on (``would_act``), whatever the link's mode: the chain applies the mode, and
caches the raw verdict, so promoting a guard re-screens nothing. A deny is a
:class:`~governor_core.ports.guard.Block`; anything else is an
:class:`~governor_core.ports.guard.Allow` (a classifier never redacts).

**Fails closed.** When no source could answer, or the escalation that should
settle an answer could not, the guard raises :class:`DecisionGuardUnavailable`
(an enforcing use raises ``DecisionFallbackExhaustedError`` itself), so the
chain blocks and caches nothing: the next request asks again.

**Each new item, not the transcript** (architecture 7.3). The chain hands the
guard one item at a time, and the verdict cache means each is asked once.
Jev's long inputs run in a slower, less accurate mode, so an item longer than
``window_chars`` is asked as overlapping windows, concurrently, and any
window's deny blocks the item. Each window after the first starts with the
item's first ``head_chars`` characters, so a question that needs the item's
opening (a G4 call's tool name, which the MCP hook writes first) can still be
answered from every window. An item that needs more than ``max_windows``
windows blocks unasked: it cannot be screened within the request budget.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Final, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from governor_core.decisions import (
    Action,
    AdverseReading,
    DecisionMode,
    DecisionPolicy,
    DecisionResult,
    DecisionUse,
    Escalation,
    Outcome,
)
from governor_core.guard_chain import GuardMode
from governor_core.ports.decisions import DecisionInput
from governor_core.ports.guard import Allow, Block, GuardInput, Verdict

__all__ = [
    "DECISION_GUARD",
    "CalibratedGuard",
    "DecisionGuard",
    "DecisionGuardOptions",
    "DecisionGuardUnavailable",
    "guard_policy",
    "window_fits",
    "windows",
]

DECISION_GUARD: Final = "decision"
"""The adapter name a chain link selects the classifier guard by."""


_CUT: Final = "\n...\n"
"""What joins a window's repeated head to its body."""


def window_fits(size: int, overlap: int, head: int) -> bool:
    """Whether a window of ``size`` leaves room for its head, the cut marker and more than ``overlap``."""
    return size - (head + len(_CUT) if head else 0) > overlap


class DecisionGuardUnavailable(RuntimeError):
    """No source could answer (or settle) the guard's question: the chain blocks."""


@runtime_checkable
class CalibratedGuard(Protocol):
    """A guard whose verdicts depend on calibration records: the root keys its cache by them."""

    @property
    def calibration(self) -> str: ...


class DecisionGuardOptions(BaseModel):
    """A ``decision`` link's options.

    ``mode`` is the link's own, which the root passes in: it decides which
    records the calibration gate demands (an enforcing guard needs calibrated
    ones). ``use`` names the ``decision.<use>`` span; by default it is the
    question's name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(pattern=r"^[a-z][a-z0-9_.-]*@v[1-9][0-9]*$")
    adverse: str = "when:true"
    """An ``AdverseReading`` label; the guard questions are adverse when true."""
    use: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_.-]*$")
    mode: GuardMode = GuardMode.SHADOW
    window_chars: PositiveInt = 4000
    overlap_chars: int = Field(default=200, ge=0)
    head_chars: int = Field(default=200, ge=0)
    max_windows: PositiveInt = 8

    @model_validator(mode="after")
    def _overlap_fits(self) -> DecisionGuardOptions:
        if not window_fits(self.window_chars, self.overlap_chars, self.head_chars):
            raise ValueError("overlap_chars and head_chars must leave room in window_chars")
        return self

    @property
    def use_name(self) -> str:
        return self.use or self.question.partition("@")[0]


def guard_policy(
    use: str,
    question: str,
    adverse: AdverseReading,
    mode: GuardMode,
    *,
    escalate_to: str | None,
) -> DecisionPolicy:
    """A guard's policy: deny the adverse, escalate the rest to the judge, deny what stays unsettled.

    With no escalation source, the uncertain band and refusals deny at once.
    Nothing a guard cannot settle proceeds: it fails closed.
    """
    unsettled = Action.ESCALATE if escalate_to is not None else Action.DENY
    return DecisionPolicy(
        use=use,
        question=question,
        mode=DecisionMode.ENFORCE if mode is GuardMode.ENFORCE else DecisionMode.SHADOW,
        adverse=adverse,
        on_adverse=Action.DENY,
        on_uncertain=unsettled,
        on_refusal=unsettled,
        on_unavailable=Action.DENY,
        escalation=(
            Escalation(to=escalate_to, unresolved=Action.DENY) if escalate_to is not None else None
        ),
    )


def windows(text: str, size: int, overlap: int, head: int = 0) -> list[str]:
    """``text`` cut into windows of at most ``size`` characters, each sharing ``overlap`` with the last.

    The overlap keeps a short instruction that straddles a cut whole in one
    window. Every window after the first starts with the text's first ``head``
    characters and a ``\n...\n`` marker, inside ``size``. Text no longer than
    ``size`` is one window.
    """
    if not window_fits(size, overlap, head):
        raise ValueError("a window must be longer than its overlap and head")
    if len(text) <= size:
        return [text]
    prefix = text[:head] + _CUT if head else ""
    body = size - len(prefix)
    parts = [text[:size]]
    start = size - overlap
    while start + overlap < len(text):
        parts.append(prefix + text[start : start + body])
        start += body - overlap
    return parts


class DecisionGuard:
    """Asks one calibrated question of each item; blocks when the policy would deny."""

    def __init__(
        self,
        use: DecisionUse,
        *,
        window_chars: int = 4000,
        overlap_chars: int = 200,
        head_chars: int = 200,
        max_windows: int = 8,
    ) -> None:
        if not window_fits(window_chars, overlap_chars, head_chars):
            raise ValueError("window_chars must be larger than overlap_chars and head_chars")
        self._use = use
        self._window = window_chars
        self._overlap = overlap_chars
        self._head = head_chars
        self._max_windows = max_windows
        bound = use.bound
        # Everything a verdict depends on besides the content: each record
        # (thresholds and status included, so a refit retires its verdicts),
        # the reading, and how items are cut into windows.
        records = ";".join(
            f"{name}={record.id}@{record.question_digest}:{record.status.value}:"
            f"{record.thresholds.lower:g}-{record.thresholds.upper:g}"
            for name, record in sorted(bound.records.items())
        )
        self._calibration = (
            f"{records};adverse={bound.policy.adverse.label};"
            f"windows={window_chars}/{overlap_chars}/{head_chars}/{max_windows}"
        )

    @property
    def calibration(self) -> str:
        """The records this guard reads answers against: recalibrating any retires its verdicts."""
        return self._calibration

    @property
    def use(self) -> DecisionUse:
        return self._use

    async def check(self, input: GuardInput) -> Verdict:
        name = self._use.policy.use
        parts = windows(input.content, self._window, self._overlap, self._head)
        if len(parts) > self._max_windows:
            return Block(
                reason=f"{name}: too long to classify ({len(parts)} windows, at most "
                f"{self._max_windows})"
            )
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(self._use.decide(DecisionInput(text=p))) for p in parts]
        return self._verdict([t.result() for t in tasks])

    def _verdict(self, results: Sequence[DecisionResult]) -> Verdict:
        name = self._use.policy.use
        if any(r.outcome is Outcome.UNAVAILABLE for r in results):
            raise DecisionGuardUnavailable(f"{name}: no decision source could answer")
        denied = [r for r in results if r.would_act is Action.DENY]
        if not denied:
            return Allow()
        worst = max(denied, key=lambda r: -1.0 if r.risk is None else r.risk)
        # Reasons reach logs and the gateway's client: name the use, the
        # outcome, the source and the risk, never the screened text.
        risk = "" if worst.risk is None else f", risk {worst.risk:.2f}"
        how = " after escalation" if worst.escalated else ""
        return Block(reason=f"{name}: {worst.outcome.value}{how} ({worst.source}{risk})")
