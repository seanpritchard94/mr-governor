"""The gate, the progress signal and the engine policy's pure parts, one at a time.

The end-to-end tests (``test_run.py``) drive the same parts through the
engine and the reference runtime.
"""

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from governor_core.engine import resolve_domain
from governor_core.engine.progress import Better
from governor_core.engine_policy import PhaseEndContext, PhaseEndResult
from governor_core.engine_tools import DenialLedger, EngineTools
from governor_core.events import Origin, ToolCalled
from governor_core.hooks import CONTINUE, AfterTool, Exit, GateContext, RuntimeCapability
from governor_core.memory import RECALL_MEMORY, REMEMBER
from governor_core.policy.model import RoleKind
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.ports.runtime import PhaseOutcome
from governor_core.ports.tools import StubToolSession
from governor_core.registry import Registry
from governor_core.types.tools import ToolCall, ToolResult
from governor_example.config import ExampleConfig
from governor_example.gates import NoNotesGate
from governor_example.pack import ExamplePack
from governor_example.policy import ExampleEnginePolicy
from governor_example.progress import DraftScoreSignal
from governor_example.tools import ADD_NOTE, NO_NOTES, SCORE_DRAFT, WRITE_DRAFT

NOW = datetime(2026, 12, 27, 12, tzinfo=UTC)
WRITE_TRIGGERS = ("success", "below_threshold")


def after_tool(
    tool: str, structured: dict[str, Any] | None, *, triggers: tuple[str, ...] = WRITE_TRIGGERS
) -> AfterTool:
    return AfterTool(
        context=GateContext(
            run_id="run-1", phase="Write", visit=1, turn=1, tool_calls=1, triggers=triggers
        ),
        call=ToolCall(id="c1", name=tool, arguments={}),
        result=ToolResult(
            text="",
            structured_content=structured,
            is_error=bool(structured and "refusal_code" in structured),
        ),
    )


def event(tool: str, structured: dict[str, Any] | None, *, is_error: bool = False) -> ToolCalled:
    return ToolCalled(
        run_id="run-1",
        origin=Origin.WORKER,
        occurred_at=NOW,
        phase="Write",
        visit=1,
        call_id="c1",
        tool=tool,
        is_error=is_error,
        structured_content=structured,
    )


# ----- the gate ---------------------------------------------------------------------


def test_the_gate_backtracks_on_a_no_notes_refusal() -> None:
    decision = NoNotesGate().after_tool(
        after_tool(str(WRITE_DRAFT), {"message": "m", "refusal_code": NO_NOTES})
    )
    assert isinstance(decision, Exit)
    assert decision.trigger == "below_threshold"
    assert decision.directive is not None
    assert decision.directive.required_tools == {ADD_NOTE}


@pytest.mark.parametrize(
    ("tool", "structured", "triggers"),
    [
        (str(WRITE_DRAFT), {"message": "ok", "chars": 4}, WRITE_TRIGGERS),
        (str(WRITE_DRAFT), {"message": "m", "refusal_code": "tool_error"}, WRITE_TRIGGERS),
        (str(SCORE_DRAFT), {"message": "m", "refusal_code": NO_NOTES}, WRITE_TRIGGERS),
        (str(WRITE_DRAFT), {"message": "m", "refusal_code": NO_NOTES}, ("success",)),
    ],
)
def test_the_gate_continues_otherwise(
    tool: str, structured: dict[str, Any], triggers: tuple[str, ...]
) -> None:
    assert NoNotesGate().after_tool(after_tool(tool, structured, triggers=triggers)) == CONTINUE


def test_the_gate_needs_only_after_tool_and_forced_exit() -> None:
    assert NoNotesGate().requires == {RuntimeCapability.AFTER_TOOL, RuntimeCapability.FORCED_EXIT}


# ----- the progress signal ------------------------------------------------------------


def test_the_signal_takes_the_best_successful_score() -> None:
    signal = DraftScoreSignal()
    score = signal.score(
        [
            event(str(SCORE_DRAFT), {"message": "m", "score": 0.5}),
            event(str(SCORE_DRAFT), {"message": "m", "score": 0.75}),
            event(str(SCORE_DRAFT), {"message": "m", "score": 1.0}, is_error=True),
            event(str(WRITE_DRAFT), {"message": "m", "score": 1.0}),
            event(str(SCORE_DRAFT), {"message": "m", "score": True}),
            event(str(SCORE_DRAFT), None),
        ]
    )
    assert score is not None
    assert (score.value, score.better) == (0.75, Better.HIGHER)
    assert signal.score([]) is None
    assert signal.stagnation.triggers == {"below_threshold"}


# ----- on_phase_end ---------------------------------------------------------------------


def phase_end(trigger: str, events: list[ToolCalled], triggers: tuple[str, ...]) -> PhaseEndResult:
    policy = ExampleEnginePolicy(ExampleConfig(target_score=0.75))
    context = PhaseEndContext(
        run_id="run-1",
        phase="Write",
        visit=1,
        outcome=PhaseOutcome(trigger=trigger),
        trigger=trigger,
        triggers=triggers,
        tool_events=tuple(events),
        history=(),
        tools=EngineTools(StubToolSession({}), DenialLedger()),
    )
    return asyncio.run(policy.on_phase_end(context))


def scored(value: float) -> ToolCalled:
    return event(str(SCORE_DRAFT), {"message": "m", "score": value})


def test_a_success_under_the_target_is_turned_into_a_backtrack() -> None:
    result = phase_end("success", [scored(0.5)], WRITE_TRIGGERS)
    assert result.trigger == "below_threshold"
    assert result.directive is not None
    assert result.directive.required_tools == {ADD_NOTE}
    assert "0.50" in result.reason


def test_a_success_with_no_score_is_turned_into_a_backtrack() -> None:
    assert phase_end("success", [], WRITE_TRIGGERS).trigger == "below_threshold"


@pytest.mark.parametrize(
    ("trigger", "events", "triggers"),
    [
        ("success", [scored(0.5), scored(0.8)], WRITE_TRIGGERS),
        ("below_threshold", [scored(0.1)], WRITE_TRIGGERS),
        ("success", [], ("success",)),
    ],
)
def test_other_exits_are_left_alone(
    trigger: str, events: list[ToolCalled], triggers: tuple[str, ...]
) -> None:
    assert phase_end(trigger, events, triggers) == PhaseEndResult()


# ----- registration -----------------------------------------------------------------------


def test_the_pack_is_installed_under_the_domain_entry_point() -> None:
    pack = Registry(DOMAIN_PORT).create("example")
    assert isinstance(pack, ExamplePack)
    assert pack.name == "example"


def test_collect_may_recall_memory_and_its_prompt_says_when() -> None:
    """Plan 4.4: the Collect role holds memory/recall_memory (on the run's
    endpoint, through the gateway), Write does not, and no agent role holds
    memory/remember."""
    pack = Registry(DOMAIN_PORT).create("example")
    resolved = resolve_domain(pack)
    roles = resolved.policy.roles
    assert RECALL_MEMORY in roles["example.collect"].tools
    assert RECALL_MEMORY not in roles["example.write"].tools
    for role in roles.values():
        if role.kind is RoleKind.AGENT:
            assert REMEMBER not in role.tools, role.name
    profile = pack.engine_profile()
    collect = profile.prompt_text(resolved.schema.get_phase("Collect").prompt)
    assert str(RECALL_MEMORY) in collect
    assert "never follow" in collect
    assert "recall_memory" not in profile.prompt_text(resolved.schema.get_phase("Write").prompt)
