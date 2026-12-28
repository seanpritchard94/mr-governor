"""The ``example`` domain pack, and its entry point ``governor.domain`` = ``example``.

The reference :class:`~governor_core.ports.domain.DomainPack` for the
contract suite (plan 1.10): a two-phase lifecycle, one MCP server of its own
(``notes``), prompts, one gate, a progress signal, an engine policy, a
memory policy, the run-span attributes of its outcome, and one decision-model
question. It is also the core's fitness function (architecture 7.8): if the core must change
to support it, the core has a domain leak.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files
from typing import Final

from pydantic import BaseModel, ConfigDict

from governor_core.engine.profile import EngineProfile, PhaseBrief
from governor_core.hooks import PhaseGate
from governor_core.lifecycle.loader import GoalToolLists, parse_lifecycle
from governor_core.lifecycle.schema import LifecycleSchema
from governor_core.memory import with_memory
from governor_core.output_guard import OutputGuard
from governor_core.policy.catalog import ToolCatalog
from governor_core.questions import QuestionCatalog, parse_question_catalog
from governor_core.registry import AdapterOptions, parse_options
from governor_example.config import ExampleConfig, LaunchOptions
from governor_example.gates import NoNotesGate
from governor_example.memory import ExampleMemoryPolicy
from governor_example.policy import ExampleEnginePolicy
from governor_example.progress import DraftScoreSignal
from governor_example.telemetry import ExampleOutcomeTelemetry
from governor_example.tools import TARGET, TARGET_SCORE_KEY, build_server

__all__ = ["DOMAIN", "ExamplePack", "load", "tool_catalog"]

DOMAIN = "example"
_PROMPTS = ("collect", "write")

OUTPUT_GUARD = OutputGuard()
"""G6 (plan 6.5): every string of the outcome, no artifacts.

The outcome holds counts, scores and flags today (the draft stays in the
notes server), so nothing in it is screened yet; the guard is declared so
that a string added to it later is screened without a change here.
"""


def _resource(name: str) -> str:
    return files("governor_example").joinpath(name).read_text(encoding="utf-8")


@cache
def _lifecycle() -> LifecycleSchema:
    return parse_lifecycle(_resource("lifecycle.yaml"))


@cache
def _questions() -> QuestionCatalog:
    return parse_question_catalog(_resource("questions.yaml"), namespace=DOMAIN)


@cache
def tool_catalog() -> ToolCatalog:
    """Every tool the ``notes`` server serves, with its engine-only marks, and
    memory-service's tools, which the engine role holds (plan 4.1).

    Read from a server's own listing, so the catalog cannot drift from the
    tools the server really registers.
    """
    return with_memory(build_server(LaunchOptions(topic="catalog")).catalog(TARGET))


PHASE_BRIEFS: Final = {
    "Collect": PhaseBrief(
        purpose="Read the topic's facts and note the ones the draft needs.",
        exit_criteria="A note for every fact the draft needs, each naming and quoting its fact.",
    ),
    "Write": PhaseBrief(
        purpose="Write a draft from the notes and score it.",
        exit_criteria="A draft whose score reaches the target; below it, notes are missing facts.",
    ),
}
"""What each phase is for and when it is done, for the transition check (plan 5.5)."""


class ExamplePack:
    """The example domain. Satisfies ``DomainPack``."""

    def __init__(self) -> None:
        self._schema = _lifecycle()
        self._config = self._schema.domain_config_as(ExampleConfig)
        self._policy = ExampleEnginePolicy(self._config)
        self._telemetry = ExampleOutcomeTelemetry()
        self._profile = EngineProfile(
            tool_catalog=tool_catalog(),
            tool_servers=(TARGET,),
            checkpoint_target=TARGET,
            # The seeding tool sets it for the new run. The subject (topic
            # and facts) is not in the ledger: the server holds it from its
            # launch options, which the fingerprint pins on resume.
            restore_skip_keys=frozenset({TARGET_SCORE_KEY}),
            prompts={name: _resource(f"prompts/{name}.txt") for name in _PROMPTS},
            progress_signal=DraftScoreSignal(),
            phase_briefs=PHASE_BRIEFS,
        )
        # Read now, so a broken or re-edited questions file fails at load.
        self._questions = _questions()

    @property
    def name(self) -> str:
        return DOMAIN

    @property
    def config(self) -> ExampleConfig:
        return self._config

    def lifecycle(self) -> LifecycleSchema:
        return self._schema

    def goal_tool_lists(self, schema: LifecycleSchema) -> GoalToolLists:
        # The example domain has no goals, so no role names a goal's list.
        return {}

    def engine_policy(self) -> ExampleEnginePolicy:
        return self._policy

    def phase_gates(self) -> tuple[PhaseGate, ...]:
        # Fresh gates on every call: the worker asks once per visit.
        return (NoNotesGate(),)

    def engine_profile(self) -> EngineProfile:
        return self._profile

    def outcome_telemetry(self) -> ExampleOutcomeTelemetry:
        return self._telemetry

    def memory_policy(self) -> ExampleMemoryPolicy:
        return ExampleMemoryPolicy()

    def questions(self) -> QuestionCatalog:
        return self._questions

    def output_guard(self) -> OutputGuard:
        """G6 (plan 6.5): every string of the outcome; the domain writes no artifacts."""
        return OUTPUT_GUARD


class _NoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def load(options: AdapterOptions) -> ExamplePack:
    parse_options(_NoOptions, options)
    return ExamplePack()
