"""The resample rule, ported from GOVERNOR's ``test_directive_l1_augment.py``.

GOVERNOR's tests matched a substring of ``stack_models``' refusal message;
here the refusal is the structured code ``stack_on_resampled_split`` on a
``stack_models`` tool-call event (open finding 11). The pinned-message test
(``test_signature_matches_server_helper_output``) becomes a test across the
pack and ds-tools once 1.2 lands: ds-tools must return this code from
``reject_stack_if_resampled``.

The second half drives every exit path (the agent's signal, silence, an error
loop, the past-peak gate, a spent budget, a passed deadline) through
``on_phase_end`` on the real path, and checks a ``success`` exit is never
touched.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from governor_core.budget import BudgetDimension
from governor_core.engine_policy import PhaseEndContext, PhaseEndResult, resolve_phase_end
from governor_core.engine_tools import EngineTools
from governor_core.events import ToolCalled
from governor_core.ports.runtime import PhaseOutcome
from governor_core.types.directives import BacktrackDirective
from governor_data_science.pack.directives import (
    RESAMPLE_BAN_NOTE,
    apply_resample_rule,
    saw_resample_refusal,
)
from governor_data_science.pack.results import REFUSAL_STACK_ON_RESAMPLED
from governor_data_science.pack.tools import Tool, qualify

if TYPE_CHECKING:
    from tests.conftest import EngineHarness, FakeDsTools, MakeEvent

RESAMPLE = Tool.RESAMPLE
NOW = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)


@pytest.fixture
def refusal(make_event: MakeEvent) -> ToolCalled:
    """A stack_models L1 refusal, as ds-tools reports it."""
    return make_event(
        "stack_models",
        {"refusal": {"code": REFUSAL_STACK_ON_RESAMPLED}},
        is_error=True,
        n=2,
    )


@pytest.fixture
def ok(make_event: MakeEvent) -> ToolCalled:
    return make_event("fit_lightgbm", {"metrics": {"balanced_accuracy": 0.8}})


def d(
    *,
    required: tuple[str, ...] = (),
    forbidden: tuple[str, ...] = (),
    rationale: str = "",
    hypothesis: str = "",
) -> BacktrackDirective:
    return BacktrackDirective(
        hypothesis=hypothesis,
        required_tools=frozenset(qualify(t) for t in required),
        forbidden_tools=frozenset(qualify(t) for t in forbidden),
        rationale=rationale,
    )


class TestAugmentExistingDirective:
    def test_resample_added_to_empty_forbidden_list(
        self, ok: ToolCalled, refusal: ToolCalled
    ) -> None:
        result = apply_resample_rule(
            d(hypothesis="h", required=("create_formula_column",), rationale="r"), [ok, refusal]
        )
        assert result is not None
        assert result.forbidden_tools == {RESAMPLE}
        assert result.rationale.startswith("r\n\n")
        assert RESAMPLE_BAN_NOTE in result.rationale
        assert result.hypothesis == "h"

    def test_resample_appended_to_existing_forbidden_list(self, refusal: ToolCalled) -> None:
        result = apply_resample_rule(d(forbidden=("target_encode",)), [refusal])
        assert result is not None
        assert result.forbidden_tools == {qualify("target_encode"), RESAMPLE}

    def test_no_l1_refusal_returns_unmodified(self, ok: ToolCalled) -> None:
        directive = d(required=("drop_columns",))
        assert apply_resample_rule(directive, [ok]) is directive

    def test_none_directive_with_no_refusal_stays_none(self, ok: ToolCalled) -> None:
        assert apply_resample_rule(None, [ok]) is None

    def test_directive_synthesized_when_l1_fired_without_one(self, refusal: ToolCalled) -> None:
        result = apply_resample_rule(None, [refusal])
        assert result is not None
        assert result.required_tools == frozenset()
        assert result.forbidden_tools == {RESAMPLE}

    def test_only_stack_models_refusal_counts(self, make_event: MakeEvent) -> None:
        # The refusing tool is stack_models (open finding 11), not resample.
        other = make_event("resample", {"refusal": {"code": REFUSAL_STACK_ON_RESAMPLED}})
        assert not saw_resample_refusal([other])
        unrelated = make_event("stack_models", {"refusal": {"code": "something_else"}})
        assert not saw_resample_refusal([unrelated])


class TestRequiredForbiddenConflictResolution:
    def test_resample_stripped_from_required_when_added_to_forbidden(
        self, refusal: ToolCalled
    ) -> None:
        directive = d(
            hypothesis="remove resample to unblock stack",
            required=("resample",),
            forbidden=("add_lag_features", "create_formula_column", "log_transform"),
            rationale="agent's rationale",
        )
        result = apply_resample_rule(directive, [refusal])
        assert result is not None
        assert RESAMPLE in result.forbidden_tools
        assert RESAMPLE not in result.required_tools
        assert "stripped" in result.rationale
        assert "ban is authoritative" in result.rationale
        assert qualify("add_lag_features") in result.forbidden_tools

    def test_no_change_when_resample_already_banned_and_not_required(
        self, refusal: ToolCalled
    ) -> None:
        directive = d(
            required=("create_formula_column",), forbidden=("resample",), rationale="preserved"
        )
        result = apply_resample_rule(directive, [refusal])
        assert result == directive

    def test_rationale_explains_strip_when_it_happens(self, refusal: ToolCalled) -> None:
        result = apply_resample_rule(d(required=("resample",)), [refusal])
        assert result is not None
        assert "stripped" in result.rationale
        assert "create_formula_column" in result.rationale
        assert "load_or_split" in result.rationale

    def test_rationale_omits_strip_note_when_nothing_was_stripped(
        self, refusal: ToolCalled
    ) -> None:
        result = apply_resample_rule(d(required=("create_formula_column",)), [refusal])
        assert result is not None
        assert "Engine-augmented" in result.rationale
        assert "stripped" not in result.rationale


# ----- every exit path, through on_phase_end -------------------------------------------

EXITS = {
    # name: (outcome, the visit's trigger before overrides)
    "agent signal": (PhaseOutcome(trigger="below_threshold"), "below_threshold"),
    "silence gate": (
        PhaseOutcome(trigger="below_threshold", exited_by="silence"),
        "below_threshold",
    ),
    "error loop": (
        PhaseOutcome(trigger="data_issue", exited_by="consecutive_errors"),
        "data_issue",
    ),
    "past-peak gate": (
        PhaseOutcome(trigger="below_threshold", exited_by="ds.scorecard"),
        "below_threshold",
    ),
    "budget": (PhaseOutcome(exhausted=BudgetDimension.TOOL_CALLS), "data_issue"),
    "deadline": (PhaseOutcome(exhausted=BudgetDimension.DEADLINE), "data_issue"),
}


def end_context(
    harness: EngineHarness,
    tools: EngineTools,
    outcome: PhaseOutcome,
    trigger: str,
    events: list[ToolCalled],
    phase: str = "Tuning",
) -> PhaseEndContext:
    schema = harness.pack.lifecycle()
    return PhaseEndContext(
        run_id="run-1",
        phase=phase,
        visit=3,
        outcome=outcome,
        trigger=trigger,
        triggers=schema.get_phase(phase).triggers,
        tool_events=tuple(events),
        history=(),
        tools=tools,
    )


def run_end(
    harness: EngineHarness, outcome: PhaseOutcome, trigger: str, events: list[ToolCalled]
) -> tuple[PhaseEndResult, PhaseEndContext]:
    policy = harness.pack.engine_policy()
    seen: list[PhaseEndContext] = []

    async def body(tools: EngineTools) -> PhaseEndResult:
        context = end_context(harness, tools, outcome, trigger, events)
        seen.append(context)
        return await policy.on_phase_end(context)

    result = harness.run("on_phase_end", body)
    return result, seen[0]


@pytest.mark.parametrize("path", sorted(EXITS))
def test_every_backtrack_exit_gets_the_ban(
    path: str, harness: EngineHarness, ds: FakeDsTools, ok: ToolCalled, refusal: ToolCalled
) -> None:
    ds.seed()
    outcome, trigger = EXITS[path]
    result, context = run_end(harness, outcome, trigger, [ok, refusal])
    end = resolve_phase_end(context, result)
    assert end.trigger == trigger
    assert end.directive is not None
    assert RESAMPLE in end.directive.forbidden_tools
    assert end.overridden


@pytest.mark.parametrize("path", sorted(EXITS))
def test_no_refusal_no_directive(
    path: str, harness: EngineHarness, ds: FakeDsTools, ok: ToolCalled
) -> None:
    ds.seed()
    outcome, trigger = EXITS[path]
    result, context = run_end(harness, outcome, trigger, [ok])
    end = resolve_phase_end(context, result)
    assert end.directive is None
    assert not end.overridden


def test_merges_into_the_agents_directive(
    harness: EngineHarness, ds: FakeDsTools, refusal: ToolCalled
) -> None:
    ds.seed()
    own = d(hypothesis="try lags", required=("add_lag_features", "resample"), rationale="mine")
    result, context = run_end(
        harness,
        PhaseOutcome(trigger="below_threshold", directive=own),
        "below_threshold",
        [refusal],
    )
    end = resolve_phase_end(context, result)
    assert end.directive is not None
    assert end.directive.hypothesis == "try lags"
    assert end.directive.required_tools == {qualify("add_lag_features")}
    assert RESAMPLE in end.directive.forbidden_tools
    assert end.directive.rationale.startswith("mine")


def test_success_exit_is_never_touched(
    harness: EngineHarness, ds: FakeDsTools, refusal: ToolCalled
) -> None:
    ds.seed()
    result, context = run_end(harness, PhaseOutcome(trigger="success"), "success", [refusal])
    end = resolve_phase_end(context, result)
    assert end.trigger == "success"
    assert end.directive is None
    assert not end.overridden
