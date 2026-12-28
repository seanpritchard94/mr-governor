"""The research domain's memory policy (plan 4.2)."""

from __future__ import annotations

from governor_core.memory_policy import (
    PhaseMemoryContext,
    RecalledMemory,
    RunMemoryContext,
    check_rendered,
)
from governor_core.ports.runtime import PhaseOutcome
from governor_core.types.messages import Source
from governor_example.memory import BACKTRACK, OUTCOME, ExampleMemoryPolicy, memory_scope

POLICY = ExampleMemoryPolicy()


def visit(trigger: str) -> PhaseMemoryContext:
    return PhaseMemoryContext(
        run_id="run-1",
        phase="Draft",
        visit=1,
        goal=None,
        outcome=PhaseOutcome(trigger=trigger),
        trigger=trigger,
        directive=None,
        success_trigger="success",
        tool_events=(),
        history=(),
    )


def test_the_scope_is_the_corpus_whatever_the_question() -> None:
    one = memory_scope("c" * 64, "a" * 64)
    two = memory_scope("c" * 64, "b" * 64)
    assert one.key == two.key and one.key.startswith("corpus.")
    assert (one.source_hash, two.source_hash) == ("a" * 64, "b" * 64)
    assert memory_scope("d" * 64, "a" * 64).key != one.key


def test_only_a_backtrack_is_distilled_from_a_visit() -> None:
    assert POLICY.distill_phase(visit("success")) == ()
    (fact,) = POLICY.distill_phase(visit("needs_evidence"))
    assert fact.kind == BACKTRACK
    assert "ended with needs_evidence" in fact.content


def test_the_run_outcome() -> None:
    (fact,) = POLICY.distill_run(
        RunMemoryContext(
            run_id="run-1",
            goal=None,
            termination_reason="terminal_success",
            history=(),
            domain_outcome={
                "evidence_count": 3,
                "score": 0.9,
                "target_score": 0.8,
                "reached_target": True,
            },
        )
    )
    assert fact.kind == OUTCOME
    assert (
        "3 saved quotes and an answer score of 0.90 against a target of 0.80 (reached)"
        in fact.content
    )


def test_render_ranks_the_same_question_first() -> None:
    scope = memory_scope("c" * 64, "a" * 64)
    items = (
        RecalledMemory(
            id="m1", kind=OUTCOME, content="Other question: score 0.5.", source_hash="b" * 64
        ),
        RecalledMemory(
            id="m2", kind=OUTCOME, content="Same question: score 0.9.", source_hash="a" * 64
        ),
    )
    sections = POLICY.render("Draft", items, scope)
    assert [s.text for s in sections if s.source is Source.MEMORY] == [
        "Same question: score 0.9.",
        "Other question: score 0.5.",
    ]
    check_rendered(sections, items)
