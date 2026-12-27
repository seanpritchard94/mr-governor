"""EnginePolicy: the null policy, phase outcomes and applying on_phase_end overrides."""

import asyncio
from collections.abc import Coroutine
from typing import Any

import pytest
from pydantic import ValidationError

from governor_core.budget import BudgetDimension
from governor_core.engine_policy import (
    EnginePolicy,
    FinalizeContext,
    HaltContext,
    NullEnginePolicy,
    PhaseEndContext,
    PhaseEndResult,
    PolicyOverrideError,
    PreflightContext,
    Proceed,
    resolve_phase_end,
)
from governor_core.engine_tools import DenialLedger, EngineTools
from governor_core.policy import QualifiedTool
from governor_core.ports.runtime import PhaseOutcome
from governor_core.ports.tools import StubToolSession
from governor_core.types.directives import BacktrackDirective

RESAMPLE = QualifiedTool.parse("ds-tools/resample")


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def _tools() -> EngineTools:
    return EngineTools(StubToolSession({}), DenialLedger())


def _end(outcome: PhaseOutcome, trigger: str) -> PhaseEndContext:
    return PhaseEndContext(
        run_id="r",
        phase="Modeling",
        visit=3,
        outcome=outcome,
        trigger=trigger,
        triggers=("success", "below_threshold", "data_issue"),
        tool_events=(),
        history=(),
        tools=_tools(),
    )


def test_null_policy_declares_nothing_and_changes_nothing() -> None:
    policy = NullEnginePolicy()
    assert isinstance(policy, EnginePolicy)
    assert policy.declared_tools == frozenset()
    assert run(policy.preflight(PreflightContext(run_id="r", tools=_tools()))) == Proceed()
    context = _end(PhaseOutcome(trigger="success"), "success")
    assert resolve_phase_end(context, run(policy.on_phase_end(context))).overridden is False
    assert policy.should_halt(HaltContext(run_id="r", history=(), last_trigger="success")) is None
    assert run(policy.finalize(_finalize())) == {}


def _finalize() -> FinalizeContext:
    return FinalizeContext(run_id="r", history=(), tools=_tools())


def test_overrides_replace_trigger_and_directive_and_are_flagged() -> None:
    own = BacktrackDirective(required_tools=frozenset({RESAMPLE}))
    context = _end(PhaseOutcome(trigger="below_threshold", directive=own), "below_threshold")
    merged = BacktrackDirective(forbidden_tools=frozenset({RESAMPLE}))
    end = resolve_phase_end(context, PhaseEndResult(directive=merged, reason="resample refused"))
    assert (end.trigger, end.directive, end.overridden, end.reason) == (
        "below_threshold",
        merged,
        True,
        "resample refused",
    )
    end = resolve_phase_end(context, PhaseEndResult(trigger="data_issue"))
    assert (end.trigger, end.directive, end.overridden) == ("data_issue", own, True)


def test_an_override_to_an_undeclared_trigger_is_refused() -> None:
    context = _end(PhaseOutcome(trigger="success"), "success")
    with pytest.raises(PolicyOverrideError):
        resolve_phase_end(context, PhaseEndResult(trigger="unplanned"))


def test_a_budget_exhausted_visit_ends_on_the_engines_trigger() -> None:
    outcome = PhaseOutcome(exhausted=BudgetDimension.TOOL_CALLS)
    end = resolve_phase_end(_end(outcome, "data_issue"), PhaseEndResult())
    assert (end.trigger, end.overridden) == ("data_issue", False)


def test_an_outcome_has_exactly_one_ending() -> None:
    with pytest.raises(ValidationError):
        PhaseOutcome()
    with pytest.raises(ValidationError):
        PhaseOutcome(trigger="success", exhausted=BudgetDimension.COST)
    with pytest.raises(ValidationError):
        PhaseOutcome(exhausted=BudgetDimension.COST, directive=BacktrackDirective())


def test_a_directive_cannot_require_and_forbid_one_tool() -> None:
    with pytest.raises(ValidationError):
        BacktrackDirective(
            required_tools=frozenset({RESAMPLE}), forbidden_tools=frozenset({RESAMPLE})
        )


def test_an_override_can_clear_the_directive() -> None:
    own = BacktrackDirective(required_tools=frozenset({RESAMPLE}))
    context = _end(PhaseOutcome(trigger="below_threshold", directive=own), "below_threshold")
    end = resolve_phase_end(context, PhaseEndResult(trigger="success", clear_directive=True))
    assert (end.trigger, end.directive, end.overridden) == ("success", None, True)
    with pytest.raises(ValidationError):
        PhaseEndResult(directive=own, clear_directive=True)
