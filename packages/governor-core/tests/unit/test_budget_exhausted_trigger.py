"""The trigger of a budget-exhausted exit (architecture 7.7).

The first group ports the behaviour of GOVERNOR's `_choose_stuck_exit_trigger`
(`specialist.py`), which had no tests of its own; GOVERNOR exercised it only
through the failure-loop gate (`test_cleaning_coerce.py`, where a Cleaning
phase with `success` and `data_issue` exits on `data_issue`).
"""

import pytest

from governor_core.lifecycle import (
    LifecycleSchema,
    NoTransitionError,
    choose_budget_exhausted_trigger,
)

GOVERNOR_ORDER = ("data_issue", "below_threshold")


def _choose(*triggers: str) -> str:
    return choose_budget_exhausted_trigger(
        triggers, preference=GOVERNOR_ORDER, success_trigger="success"
    )


def test_prefers_data_issue() -> None:
    assert _choose("success", "below_threshold", "data_issue") == "data_issue"


def test_then_below_threshold() -> None:
    assert _choose("success", "retry", "below_threshold") == "below_threshold"


def test_then_the_first_other_non_success_trigger() -> None:
    assert _choose("success", "retry", "failure") == "retry"


def test_success_only_for_a_phase_with_nothing_else() -> None:
    # GOVERNOR's EDA phase declares only `success`.
    assert _choose("success") == "success"


def test_the_cleaning_phase_from_governors_failure_loop_test() -> None:
    assert _choose("success", "data_issue") == "data_issue"


def test_only_the_phases_own_triggers_count() -> None:
    # The preference names data_issue, but this phase does not declare it.
    assert _choose("success", "below_threshold") == "below_threshold"


def test_no_preference_takes_the_first_non_success_trigger() -> None:
    assert (
        choose_budget_exhausted_trigger(
            ("success", "b", "a"), preference=(), success_trigger="success"
        )
        == "b"
    )


def test_a_custom_success_trigger() -> None:
    assert (
        choose_budget_exhausted_trigger(("done", "redo"), preference=(), success_trigger="done")
        == "redo"
    )
    assert (
        choose_budget_exhausted_trigger(("done",), preference=(), success_trigger="done") == "done"
    )


def test_no_transitions_is_an_error() -> None:
    with pytest.raises(NoTransitionError):
        _choose()


@pytest.mark.parametrize(
    ("phase", "trigger"),
    [("Gather", "success"), ("Draft", "data_issue"), ("Review", "data_issue")],
)
def test_through_the_lifecycle(example_schema: LifecycleSchema, phase: str, trigger: str) -> None:
    # Review declares below_threshold before data_issue; the lifecycle's order still wins.
    assert example_schema.budget_exhausted_trigger(phase) == trigger
