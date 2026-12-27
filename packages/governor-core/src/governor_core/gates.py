"""The core's generic phase gates (architecture 7.7, plan 1.5).

Ported from GOVERNOR's ``Specialist`` loop, where they were inline counters:

- :class:`SilenceGate`: the model answered with text only, several turns in
  a row (``_MAX_CONSECUTIVE_SILENT_RESPONSES``).
- :class:`ConsecutiveErrorsGate`: several tool calls in a row returned an
  error (``_MAX_CONSECUTIVE_ERRORS``).
- :class:`InvalidTriggerGate`: the model kept finishing with a trigger the
  phase does not declare (``_MAX_CONSECUTIVE_INVALID_TRIGGERS``).

GOVERNOR's fourth counter, the per-phase tool-call limit, is not a gate: it
is the budget breaker over ``PhaseSpec.budgets``, which the runtime runs.

A gate keeps per-visit counters, so build a fresh set for every visit
(:func:`generic_gates`). The gates steer workflow quality only; none is a
security control (principle 1).

**Who rejects an invalid trigger.** A gate cannot refuse one call (a
decision is ``Continue``, ``Inject`` or ``Exit``), so the runtime rejects a
finish call whose trigger the phase does not declare and asks the model
again, and :class:`InvalidTriggerGate` only counts those calls and exits on
the last one (decision record 0003, note 2). The runtime calls
``before_tool`` for the finish tool and never ``after_tool``.
"""

from __future__ import annotations

import re
from typing import ClassVar

from governor_core.hooks import (
    CONTINUE,
    AfterModel,
    AfterTool,
    BaseGate,
    BeforeTool,
    Exit,
    GateDecision,
    PhaseGate,
    RuntimeCapability,
)

__all__ = [
    "FINISH_TOOL",
    "MAX_CONSECUTIVE_ERRORS",
    "MAX_CONSECUTIVE_INVALID_TRIGGERS",
    "MAX_CONSECUTIVE_SILENT_RESPONSES",
    "ConsecutiveErrorsGate",
    "InvalidTriggerGate",
    "SilenceGate",
    "generic_gates",
]

FINISH_TOOL = "signal_transition"
"""The finish tool's name (architecture 7.7). It is unqualified: the runtime
serves it, not the gateway."""

MAX_CONSECUTIVE_SILENT_RESPONSES = 3
MAX_CONSECUTIVE_ERRORS = 5
MAX_CONSECUTIVE_INVALID_TRIGGERS = 3

_TRIGGER = re.compile(r"^[a-z][a-z0-9_]*$")
_EXIT_ONLY: frozenset[RuntimeCapability] = frozenset({RuntimeCapability.FORCED_EXIT})


class SilenceGate(BaseGate):
    """Exit with ``trigger`` after ``limit`` model turns in a row with no tool call.

    GOVERNOR's silent-response gate: without it a model that keeps writing
    prose instead of calling ``signal_transition`` is re-prompted forever,
    because the tool-call budget only counts tool calls. The runtime adds
    the re-prompt after a silent turn; this gate only counts.
    """

    emits: ClassVar[frozenset[RuntimeCapability]] = _EXIT_ONLY

    def __init__(self, trigger: str, *, limit: int = MAX_CONSECUTIVE_SILENT_RESPONSES) -> None:
        self._trigger = trigger
        self._limit = limit
        self._silent = 0

    def after_model(self, event: AfterModel) -> GateDecision:
        if event.response.message.tool_calls:
            self._silent = 0
            return CONTINUE
        self._silent += 1
        if self._silent < self._limit:
            return CONTINUE
        return Exit(
            trigger=self._trigger,
            reason=(
                f"The model answered {self._silent} turns in a row without calling a tool. "
                "Further re-prompts would spend budget without progress."
            ),
        )


class ConsecutiveErrorsGate(BaseGate):
    """Exit with ``trigger`` after ``limit`` tool results in a row that are errors.

    GOVERNOR's failure-loop gate, which caught a model retrying a tool that
    could not do what it needed. A success resets the count. Calls the
    runtime refuses itself (a forbidden tool, a rejected finish) never reach
    ``after_tool``, so they do not count, as in GOVERNOR. A gateway denial
    does count: the model sees it as an error result.
    """

    emits: ClassVar[frozenset[RuntimeCapability]] = _EXIT_ONLY

    def __init__(self, trigger: str, *, limit: int = MAX_CONSECUTIVE_ERRORS) -> None:
        self._trigger = trigger
        self._limit = limit
        self._errors = 0

    def after_tool(self, event: AfterTool) -> GateDecision:
        if not event.result.is_error:
            self._errors = 0
            return CONTINUE
        self._errors += 1
        if self._errors < self._limit:
            return CONTINUE
        return Exit(
            trigger=self._trigger,
            reason=(
                f"{self._errors} tool calls in a row returned errors: the available tools "
                "appear unable to do what is being attempted."
            ),
        )


class InvalidTriggerGate(BaseGate):
    """Exit after ``limit`` finish calls in a row name a trigger the phase lacks.

    The runtime rejects each such call and asks again; this gate counts them
    (a valid finish resets the count) and, on the last one, ends the visit
    with that trigger, as GOVERNOR's specialist returned it, so the engine's
    invalid-transition handling decides. A trigger that is not even a
    well-formed trigger name ends the visit with ``fallback`` instead.
    """

    emits: ClassVar[frozenset[RuntimeCapability]] = _EXIT_ONLY

    def __init__(
        self,
        fallback: str,
        *,
        finish_tool: str = FINISH_TOOL,
        limit: int = MAX_CONSECUTIVE_INVALID_TRIGGERS,
    ) -> None:
        self._fallback = fallback
        self._finish_tool = finish_tool
        self._limit = limit
        self._invalid = 0

    def before_tool(self, event: BeforeTool) -> GateDecision:
        if event.call.name != self._finish_tool:
            return CONTINUE
        trigger = event.call.arguments.get("trigger")
        if isinstance(trigger, str) and trigger in event.context.triggers:
            self._invalid = 0
            return CONTINUE
        self._invalid += 1
        if self._invalid < self._limit:
            return CONTINUE
        named = trigger if isinstance(trigger, str) and _TRIGGER.fullmatch(trigger) else None
        return Exit(
            trigger=named or self._fallback,
            reason=(
                f"{self._invalid} finish calls in a row named a trigger this phase does not "
                f"declare (last: {trigger!r}; declared: {list(event.context.triggers)})."
            ),
        )


def generic_gates(stuck_trigger: str, *, finish_tool: str = FINISH_TOOL) -> tuple[PhaseGate, ...]:
    """A fresh set of the core's gates for one visit, in the order they run.

    ``stuck_trigger`` is the trigger a stuck visit exits with: the phase's
    budget-exhausted trigger (``LifecycleSchema.budget_exhausted_trigger``),
    GOVERNOR's ``_choose_stuck_exit_trigger``.
    """
    return (
        SilenceGate(stuck_trigger),
        ConsecutiveErrorsGate(stuck_trigger),
        InvalidTriggerGate(stuck_trigger, finish_tool=finish_tool),
    )
