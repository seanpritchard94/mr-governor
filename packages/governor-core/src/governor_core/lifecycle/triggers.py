"""The trigger a budget-exhausted phase visit ends with (architecture 7.7)."""

from collections.abc import Sequence


class NoTransitionError(ValueError):
    """The phase declares no transition, so no exit trigger exists."""


def choose_budget_exhausted_trigger(
    triggers: Sequence[str], *, preference: Sequence[str], success_trigger: str
) -> str:
    """Pick the exit trigger for a visit whose budget or deadline ran out.

    Generalizes GOVERNOR's `_choose_stuck_exit_trigger`: the first trigger in
    `preference` that the phase declares, else the phase's first other
    non-success trigger, and the success trigger only for a phase that declares
    nothing else. GOVERNOR's order is the preference `(data_issue,
    below_threshold)`. Only the phase's own triggers are considered.
    """
    non_success = [t for t in triggers if t != success_trigger]
    for wanted in preference:
        if wanted in non_success:
            return wanted
    if non_success:
        return non_success[0]
    if success_trigger in triggers:
        return success_trigger
    msg = "the phase declares no transitions"
    raise NoTransitionError(msg)
