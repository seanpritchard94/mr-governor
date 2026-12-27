"""Resolving a visit's trigger to the next phase (from GOVERNOR's ``transitions.py``)."""

from __future__ import annotations

from enum import StrEnum

from governor_core.lifecycle.schema import LifecycleSchema, Phase

__all__ = ["Direction", "InvalidTransitionError", "resolve_transition", "transition_direction"]


class InvalidTransitionError(Exception):
    """The phase declares no transition for the trigger."""


def resolve_transition(phase: Phase, trigger: str) -> str | None:
    """The target phase for ``trigger``, or ``None`` for a terminal transition."""
    for transition in phase.transitions:
        if transition.on == trigger:
            return transition.target
    valid = [t.on for t in phase.transitions]
    msg = f"Phase {phase.id!r} has no transition for trigger {trigger!r}. Valid: {valid}"
    raise InvalidTransitionError(msg)


class Direction(StrEnum):
    """Where a transition goes, by position in the lifecycle's phase list."""

    FORWARD = "forward"
    BACKWARD = "backward"
    SAME = "same"
    TERMINAL = "terminal"


def transition_direction(schema: LifecycleSchema, phase: str, target: str | None) -> Direction:
    """As GOVERNOR's phase spans report it (``governor.phase.transition_direction``)."""
    if target is None:
        return Direction.TERMINAL
    order = [p.id for p in schema.phases]
    here, there = order.index(phase), order.index(target)
    if there > here:
        return Direction.FORWARD
    if there < here:
        return Direction.BACKWARD
    return Direction.SAME
