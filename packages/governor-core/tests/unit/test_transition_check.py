"""The transition check (plan 5.5): its input text, its advisory policy and the two uses."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

from governor_core.decisions import (
    Action,
    AdverseReading,
    CalibrationCatalog,
    CalibrationStatus,
    DecisionMode,
    DecisionSource,
    DecisionUse,
    core_calibration_records,
)
from governor_core.engine import (
    DIRECTIVE_QUESTION,
    DIRECTIVE_USE,
    JUSTIFIED_QUESTION,
    JUSTIFIED_USE,
    MAX_TOOL_LINES,
    DecisionTransitionCheck,
    PhaseBrief,
    TransitionVisit,
    advisory_policy,
    transition_check_text,
)
from governor_core.events import Origin, ToolCalled
from governor_core.fail_mode import FailMode
from governor_core.policy import QualifiedTool
from governor_core.ports.decisions import (
    Answer,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    Probability,
    Question,
    StubDecisionClient,
)
from governor_core.questions import core_question_catalog
from governor_core.types.directives import BacktrackDirective

NOW = datetime(2026, 12, 28, tzinfo=UTC)


def event(tool: str, args: object, result: str, *, error: bool = False) -> ToolCalled:
    return ToolCalled(
        run_id="run-1",
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase="Evaluation",
        visit=4,
        call_id=f"c-{tool}",
        tool=tool,
        is_error=error,
        arguments_preview=args if isinstance(args, str) else json.dumps(args),
        result_preview=result,
    )


def visit(**changes: object) -> TransitionVisit:
    fields: dict[str, object] = {
        "phase": "Evaluation",
        "trigger": "below_threshold",
        "target": "FeatureEngineering",
        "reasoning": "Holdout AUC is 0.79,\nbelow the 0.85 target.",
        "tool_events": (
            event("ds-tools/evaluate", {"model": "gbm", "split": "holdout"}, "AUC 0.79"),
            event("ds-tools/feature_importance", {"top": 3}, "raw counts", error=True),
        ),
    }
    fields.update(changes)
    return TransitionVisit(**fields)  # type: ignore[arg-type]  # test fields by name


DIRECTIVE = BacktrackDirective(
    hypothesis="Interaction features would lift AUC.",
    required_tools=frozenset({QualifiedTool.parse("ds-tools/add_interaction")}),
    forbidden_tools=frozenset({QualifiedTool.parse("ds-tools/drop_column")}),
    rationale="No interaction features exist.",
)


def test_the_text_follows_the_labelled_sets_layout() -> None:
    text = transition_check_text(
        visit(
            brief=PhaseBrief(purpose="Score the model.", exit_criteria="AUC at or above 0.85."),
            inbound=DIRECTIVE,
        )
    )
    assert text == "\n".join(
        [
            "Phase: Evaluation",
            "Purpose: Score the model.",
            "Exit criteria: AUC at or above 0.85.",
            "Entered by a backtrack with a directive:",
            "  Hypothesis: Interaction features would lift AUC.",
            "  Required tools: ds-tools/add_interaction",
            "  Forbidden tools: ds-tools/drop_column",
            "  Rationale: No interaction features exist.",
            "Tool calls (in order):",
            "  1. ds-tools/evaluate(model=gbm, split=holdout) -> AUC 0.79",
            "  2. ds-tools/feature_importance(top=3) -> error: raw counts",
            "Reasoning: Holdout AUC is 0.79, below the 0.85 target.",
            "Transition signalled: below_threshold -> FeatureEngineering",
        ]
    )


def test_a_bare_visit_states_what_is_missing() -> None:
    text = transition_check_text(
        visit(trigger="success", target=None, reasoning="  ", tool_events=())
    )
    assert text == "\n".join(
        [
            "Phase: Evaluation",
            "Tool calls (in order): none",
            "Reasoning: (none given)",
            "Transition signalled: success -> end of run",
        ]
    )


def test_the_tool_log_keeps_the_newest_calls() -> None:
    events = tuple(event("t/x", {"i": i}, f"r{i}") for i in range(MAX_TOOL_LINES + 5))
    lines = transition_check_text(visit(tool_events=events)).splitlines()
    assert "  (5 earlier calls not shown)" in lines
    assert "  6. t/x(i=5) -> r5" in lines
    assert lines.count("  1. t/x(i=0) -> r0") == 0
    assert sum(1 for line in lines if line.startswith("  ") and ". t/x(" in line) == MAX_TOOL_LINES


def test_arguments_that_are_not_an_object_pass_through() -> None:
    text = transition_check_text(
        visit(tool_events=(event("t/x", '{"cut": "aaa...', ""), event("t/y", "[1, 2]", "ok")))
    )
    assert '  1. t/x({"cut": "aaa...) -> (no output)' in text
    assert "  2. t/y([1, 2]) -> ok" in text


def test_overrides_and_exhaustion_are_noted() -> None:
    text = transition_check_text(
        visit(
            trigger="data_issue",
            target="Cleaning",
            signalled="success",
            override_reason="required tools unmet",
            exhausted="turns",
        )
    )
    assert "Note: the visit ended when its turns budget ran out" in text
    assert (
        "Note: the agent signalled success; the workflow replaced it (required tools unmet)."
        in text
    )
    assert text.endswith("Transition signalled: data_issue -> Cleaning")
    gated = transition_check_text(visit(exited_by="loop_gate", declared=False, target=None))
    assert "Note: the gate loop_gate ended the visit." in gated
    assert gated.endswith("below_threshold -> (not a transition this phase declares)")


def test_the_advisory_policy_flags_and_never_blocks() -> None:
    plain = advisory_policy(JUSTIFIED_USE, JUSTIFIED_QUESTION, AdverseReading(when=False))
    assert plain.mode is DecisionMode.ADVISORY
    assert not plain.can_block
    assert (plain.on_adverse, plain.on_uncertain, plain.on_refusal, plain.on_unavailable) == (
        Action.FLAG,
        Action.FLAG,
        Action.FLAG,
        Action.FLAG,
    )
    escalating = advisory_policy(
        JUSTIFIED_USE, JUSTIFIED_QUESTION, AdverseReading(when=False), escalate_to="llm-judge"
    )
    assert escalating.on_uncertain is Action.ESCALATE
    assert escalating.on_refusal is Action.ESCALATE
    assert escalating.escalation is not None
    assert escalating.escalation.unresolved is Action.FLAG
    assert not escalating.can_block


class Recording:
    def __init__(self, answers: dict[str, float]) -> None:
        self.answers = answers
        self.asked: list[tuple[str, str]] = []

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        self.asked += [(q.name, input.text) for q in questions]
        return tuple(Probability(question=q.name, p=self.answers[q.name]) for q in questions)


def _use(name: str, question: str, client: DecisionClient) -> DecisionUse:
    return DecisionUse(
        advisory_policy(name, question, AdverseReading(when=False)),
        sources=[DecisionSource(name="decisions-api", model="jev-1.16.0", client=client)],
        fail_mode=FailMode.OPEN,
        questions=core_question_catalog(),
        calibration=core_calibration_records(),
    )


def test_the_directive_question_is_asked_only_after_a_backtrack() -> None:
    client = Recording({"transition.justified": 0.9, "transition.directive-applied": 0.1})
    check = DecisionTransitionCheck(
        _use(JUSTIFIED_USE, JUSTIFIED_QUESTION, client),
        _use(DIRECTIVE_USE, DIRECTIVE_QUESTION, client),
    )
    forward = asyncio.run(check.check(visit()))
    assert forward.directive_applied is None
    assert not forward.flagged
    assert [name for name, _ in client.asked] == ["transition.justified"]

    back = asyncio.run(check.check(visit(inbound=DIRECTIVE)))
    assert back.directive_applied is not None
    assert back.flagged
    assert back.flags == (DIRECTIVE_USE,)
    # Both questions read the same text.
    assert client.asked[1][1] == client.asked[2][1]
    assert "Entered by a backtrack with a directive:" in client.asked[2][1]


def test_a_use_that_can_block_is_refused() -> None:
    record = core_calibration_records().get(JUSTIFIED_QUESTION, "jev-1.16.0")
    assert record is not None
    calibrated = record.model_copy(
        update={
            "status": CalibrationStatus.CALIBRATED,
            "dataset": "phoenix:transition@v1",
            "metrics": record.metrics.model_copy(update={"adverse": 20, "clear": 20})
            if record.metrics is not None
            else None,
        }
    )
    blocking = DecisionUse(
        advisory_policy(JUSTIFIED_USE, JUSTIFIED_QUESTION, AdverseReading(when=False)).model_copy(
            update={"mode": DecisionMode.ENFORCE, "on_adverse": Action.DENY}
        ),
        sources=[
            DecisionSource(name="decisions-api", model="jev-1.16.0", client=StubDecisionClient())
        ],
        fail_mode=FailMode.OPEN,
        questions=core_question_catalog(),
        calibration=CalibrationCatalog(records=(calibrated,)),
    )
    with pytest.raises(ValueError, match="advisory"):
        DecisionTransitionCheck(blocking)


def test_a_failing_use_cancels_the_other_and_raises_its_error() -> None:
    started = asyncio.Event()
    cancelled: list[bool] = []

    class Slow:
        async def decide(
            self, input: DecisionInput, questions: tuple[Question, ...]
        ) -> tuple[Answer, ...]:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            raise AssertionError("never answers")

    class Broken:
        async def decide(
            self, input: DecisionInput, questions: tuple[Question, ...]
        ) -> tuple[Answer, ...]:
            await started.wait()
            raise DecisionRequestError("rejected")

    check = DecisionTransitionCheck(
        _use(JUSTIFIED_USE, JUSTIFIED_QUESTION, Slow()),
        _use(DIRECTIVE_USE, DIRECTIVE_QUESTION, Broken()),
    )
    with pytest.raises(DecisionRequestError, match="rejected"):
        asyncio.run(check.check(visit(inbound=DIRECTIVE)))
    assert cancelled == [True]
