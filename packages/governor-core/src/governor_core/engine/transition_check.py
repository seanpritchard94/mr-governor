"""The transition check: after every phase visit, a decision model asks whether its transition was earned (plan 5.5).

Advisory only (architecture 7.3, plan section 8): the check flags the phase
span and blocks nothing. After every visit, whatever its trigger, it asks
whether the phase's work supports the transition it ended with
(``transition.justified``); after a backtrack, when the visit was entered
with a directive, it also asks whether the directive was applied
(``transition.directive-applied``). One question per use, so a backtracked
visit costs two calls (review queue, 5.4 item 10).

The engine calls a :class:`TransitionCheck` inside the phase span, after
``on_phase_end`` and before the span closes, so each ``decision.<use>`` span
nests under the phase span and the verdict lands on it
(:class:`~governor_core.telemetry.PhaseAttr`). A check that raises is logged
and recorded as ``error`` on the span; it never fails the run.

**The input text** (:func:`transition_check_text`) follows the layout the
core's provisional calibration records were fitted on
(``packages/governor-core/calibration/labelled/``), so the records' thresholds
read it as they read the labelled sets:

.. code-block:: text

    Phase: Evaluation
    Purpose: ...                     (the domain's PhaseBrief, if it gives one)
    Exit criteria: ...               (likewise)
    Entered by a backtrack with a directive:
      Hypothesis: ...
      Required tools: ...
      Forbidden tools: ...
      Rationale: ...
    Tool calls (in order):
      1. ds-tools/evaluate(model=gbm, split=holdout) -> AUC 0.79
    Reasoning: ...
    Transition signalled: below_threshold -> FeatureEngineering

The tool log is the visit's own events, clipped as the phase span's tool log
is (the newest :data:`MAX_TOOL_LINES` calls, the span's own cap, each preview
clipped by :func:`~governor_core.events.preview`), so the decision model sees
an excerpt, not a transcript. Tools keep their qualified ``target/tool``
names, where the labelled sets wrote bare names: a phase may call two
targets, and the name costs the model nothing to read. The
transition is the one that takes effect, after any domain override; an
override or a budget-exhausted ending is stated in a ``Note:`` line, so the
model judges the transition the run actually takes. Every part of the text
is untrusted data (worker-reported events and model-written reasoning): the
check only flags, so nothing steers on it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from governor_core.decisions.policy import (
    Action,
    AdverseReading,
    DecisionMode,
    DecisionPolicy,
    Escalation,
)
from governor_core.decisions.use import DecisionResult, DecisionUse
from governor_core.engine.profile import PhaseBrief
from governor_core.events import ToolCalled, preview
from governor_core.ports.decisions import DecisionInput
from governor_core.telemetry import TOOL_LOG_MAX_ENTRIES
from governor_core.types.base import FrozenModel
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonValue

__all__ = [
    "DIRECTIVE_QUESTION",
    "DIRECTIVE_USE",
    "JUSTIFIED_QUESTION",
    "JUSTIFIED_USE",
    "MAX_TOOL_LINES",
    "DecisionTransitionCheck",
    "TransitionCheck",
    "TransitionVerdict",
    "TransitionVisit",
    "advisory_policy",
    "transition_check_text",
]

JUSTIFIED_USE: Final = "transition-check"
"""The use that asks whether the transition was justified, on every visit."""
DIRECTIVE_USE: Final = "transition-check.directive"
"""The use that asks whether the inbound directive was applied, after a backtrack."""
JUSTIFIED_QUESTION: Final = "transition.justified@v1"
DIRECTIVE_QUESTION: Final = "transition.directive-applied@v1"

MAX_TOOL_LINES: Final = TOOL_LOG_MAX_ENTRIES
"""The newest tool calls the input lists, as the phase span's tool log. Older ones are counted, not shown."""


@dataclass(frozen=True, slots=True)
class TransitionVisit:
    """One finished visit, as the transition check sees it."""

    phase: str
    trigger: str
    """The trigger that takes effect, after ``on_phase_end``'s override."""
    target: str | None
    """Where ``trigger`` leads; ``None`` ends the run (or is undeclared, see ``declared``)."""
    reasoning: str
    """The visit's summary: model-written, untrusted."""
    tool_events: tuple[ToolCalled, ...]
    inbound: BacktrackDirective | None = None
    """The directive the visit was entered with, after a backtrack."""
    brief: PhaseBrief | None = None
    signalled: str | None = None
    """The visit's own trigger, when the domain overrode it."""
    override_reason: str = ""
    exhausted: str | None = None
    """The budget dimension that ran out, when the visit ended on one."""
    exited_by: str | None = None
    """The gate that forced the exit, if one did."""
    declared: bool = True
    """Whether the phase declares ``trigger`` (an undeclared one ends the run as invalid)."""


class TransitionVerdict(FrozenModel):
    """What the check found for one visit: one result per use it asked."""

    justified: DecisionResult
    directive_applied: DecisionResult | None = None

    @property
    def results(self) -> tuple[DecisionResult, ...]:
        if self.directive_applied is None:
            return (self.justified,)
        return (self.justified, self.directive_applied)

    @property
    def flagged(self) -> bool:
        return any(r.flagged or r.denied for r in self.results)

    @property
    def flags(self) -> tuple[str, ...]:
        """The uses that flagged, in the order asked."""
        return tuple(r.use for r in self.results if r.flagged or r.denied)


@runtime_checkable
class TransitionCheck(Protocol):
    """Asks, after a visit, whether its transition was earned. Advisory: the engine only records it."""

    async def check(self, visit: TransitionVisit) -> TransitionVerdict: ...


def advisory_policy(
    use: str, question: str, adverse: AdverseReading, *, escalate_to: str | None = None
) -> DecisionPolicy:
    """The transition check's policy for one use: advisory, accept and flag (architecture 7.3).

    An adverse answer flags. Without an escalation source, an uncertain or
    refused answer flags too; with one (``escalate_to``, the LLM judge), both
    go to it, and whatever it cannot settle flags. When no source answers the
    visit is accepted and flagged.
    """
    unsettled = Action.ESCALATE if escalate_to is not None else Action.FLAG
    return DecisionPolicy(
        use=use,
        question=question,
        mode=DecisionMode.ADVISORY,
        adverse=adverse,
        on_adverse=Action.FLAG,
        on_uncertain=unsettled,
        on_refusal=unsettled,
        on_unavailable=Action.FLAG,
        escalation=(
            Escalation(to=escalate_to, unresolved=Action.FLAG) if escalate_to is not None else None
        ),
    )


class DecisionTransitionCheck:
    """The transition check over two :class:`DecisionUse`: justified on every visit, directive after a backtrack.

    A composition root builds both uses (with their sources, records and
    advisory policies, :func:`advisory_policy`). ``directive_applied`` may be
    ``None`` to ask only the first question.
    """

    def __init__(
        self, justified: DecisionUse, directive_applied: DecisionUse | None = None
    ) -> None:
        for use in (justified, directive_applied):
            if use is not None and use.policy.can_block:
                raise ValueError(
                    f"the transition check is advisory, but use {use.policy.use!r} can block"
                )
        self._justified = justified
        self._directive_applied = directive_applied

    async def check(self, visit: TransitionVisit) -> TransitionVerdict:
        text = DecisionInput(text=transition_check_text(visit))
        directive = self._directive_applied if visit.inbound is not None else None
        if directive is None:
            return TransitionVerdict(justified=await self._justified.decide(text))
        # The two uses are independent: asked together, a slow source costs one
        # wait, not two. A task group cancels the other use when one raises, so
        # no decision call outlives the check.
        try:
            async with asyncio.TaskGroup() as group:
                justified = group.create_task(self._justified.decide(text))
                applied = group.create_task(directive.decide(text))
        except BaseExceptionGroup as group_error:
            raise group_error.exceptions[0] from group_error
        return TransitionVerdict(justified=justified.result(), directive_applied=applied.result())


def transition_check_text(visit: TransitionVisit) -> str:
    """The input text for both questions, in the layout the core's records were fitted on."""
    lines = [f"Phase: {visit.phase}"]
    brief = visit.brief
    if brief is not None and brief.purpose:
        lines.append(f"Purpose: {_one_line(brief.purpose)}")
    if brief is not None and brief.exit_criteria:
        lines.append(f"Exit criteria: {_one_line(brief.exit_criteria)}")
    if visit.inbound is not None:
        lines.extend(_directive_lines(visit.inbound))
    lines.extend(_tool_lines(visit.tool_events))
    reasoning = _one_line(visit.reasoning)
    lines.append(f"Reasoning: {reasoning}" if reasoning else "Reasoning: (none given)")
    lines.extend(_ending_notes(visit))
    lines.append(f"Transition signalled: {visit.trigger} -> {_target(visit)}")
    return "\n".join(lines)


def _directive_lines(directive: BacktrackDirective) -> list[str]:
    return [
        "Entered by a backtrack with a directive:",
        f"  Hypothesis: {_one_line(directive.hypothesis) or '(none given)'}",
        f"  Required tools: {_tool_names(directive.required_tools)}",
        f"  Forbidden tools: {_tool_names(directive.forbidden_tools)}",
        f"  Rationale: {_one_line(directive.rationale) or '(none given)'}",
    ]


def _tool_lines(events: Sequence[ToolCalled]) -> list[str]:
    if not events:
        return ["Tool calls (in order): none"]
    shown = events[-MAX_TOOL_LINES:]
    lines = ["Tool calls (in order):"]
    skipped = len(events) - len(shown)
    if skipped:
        lines.append(f"  ({skipped} earlier calls not shown)")
    for number, event in enumerate(shown, start=skipped + 1):
        lines.append(f"  {number}. {_call(event)}")
    return lines


def _call(event: ToolCalled) -> str:
    result = event.result_preview
    if not result and event.structured_content is not None:
        result = preview(json.dumps(event.structured_content, sort_keys=True))
    result = _one_line(result) or "(no output)"
    if event.is_error:
        result = f"error: {result}"
    return f"{event.tool}({_arguments(event.arguments_preview)}) -> {result}"


def _arguments(preview: str) -> str:
    """``k=v, ...`` for a JSON object's arguments; the clipped preview as it is otherwise."""
    try:
        parsed: JsonValue = json.loads(preview) if preview else {}
    except ValueError:
        return _one_line(preview)
    if not isinstance(parsed, dict):
        return _one_line(preview)
    return ", ".join(f"{key}={_value(value)}" for key, value in parsed.items())


def _value(value: JsonValue) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _ending_notes(visit: TransitionVisit) -> list[str]:
    notes: list[str] = []
    if visit.exhausted is not None:
        notes.append(
            f"Note: the visit ended when its {visit.exhausted} budget ran out, "
            "and the engine chose the transition."
        )
    elif visit.exited_by is not None:
        notes.append(f"Note: the gate {visit.exited_by} ended the visit.")
    if visit.signalled is not None and visit.signalled != visit.trigger:
        reason = f" ({_one_line(visit.override_reason)})" if visit.override_reason else ""
        notes.append(
            f"Note: the agent signalled {visit.signalled}; the workflow replaced it{reason}."
        )
    return notes


def _target(visit: TransitionVisit) -> str:
    if not visit.declared:
        return "(not a transition this phase declares)"
    return visit.target if visit.target is not None else "end of run"


def _tool_names(tools: frozenset[object]) -> str:
    return ", ".join(sorted(str(t) for t in tools)) or "none"


def _one_line(text: str) -> str:
    return " ".join(text.split())
