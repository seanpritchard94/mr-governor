"""The ``example`` domain pack, and its entry point ``governor.domain`` = ``example``.

The document-research domain (plan 8.3, research-domain spec): a
three-phase lifecycle (Gather, Draft, Review) with a read-only reviewer, its
own ``library`` server launched per run, the third-party ``fetch`` server
shared by every run, prompts, two gates, a progress signal over the answer
score, an engine policy, a memory policy, the run-span attributes of its
outcome, and one decision-model question. It keeps
the id ``example``: it grew from plan 1.10's pack, it is the reference
:class:`~governor_core.ports.domain.DomainPack` for the contract suite, and
it is the core's fitness function (architecture 7.8): if the core must change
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
from governor_core.output_guard import OutputGuard
from governor_core.questions import QuestionCatalog, parse_question_catalog
from governor_core.registry import AdapterOptions, parse_options
from governor_example.catalog import tool_catalog
from governor_example.config import ExampleConfig
from governor_example.gates import NoEvidenceGate, QuoteFailureGate
from governor_example.library import TARGET, TARGET_SCORE_KEY
from governor_example.memory import ExampleMemoryPolicy
from governor_example.policy import ExampleEnginePolicy
from governor_example.progress import AnswerScoreSignal
from governor_example.telemetry import ExampleOutcomeTelemetry

__all__ = ["DOMAIN", "ExamplePack", "load", "tool_catalog"]

DOMAIN = "example"
_PROMPTS = ("gather", "draft", "review")

OUTPUT_GUARD = OutputGuard()
"""G6 (plan 6.5): every string of the outcome, no artifacts.

The outcome holds the answer's claims and the URLs the visits fetched, so
G6 screens them before the run's outputs are kept.
"""


def _resource(name: str) -> str:
    return files("governor_example").joinpath(name).read_text(encoding="utf-8")


@cache
def _lifecycle() -> LifecycleSchema:
    return parse_lifecycle(_resource("lifecycle.yaml"))


@cache
def _questions() -> QuestionCatalog:
    return parse_question_catalog(_resource("questions.yaml"), namespace=DOMAIN)


PHASE_BRIEFS: Final = {
    "Gather": PhaseBrief(
        purpose="Find the passages in the corpus that answer the question and save them as quotes.",
        exit_criteria="A saved verbatim quote for every point a complete answer needs.",
    ),
    "Draft": PhaseBrief(
        purpose="Write an answer whose every claim cites saved evidence.",
        exit_criteria="An answer written, each claim citing evidence that supports it.",
    ),
    "Review": PhaseBrief(
        purpose="Check the answer against the evidence without changing it.",
        exit_criteria=(
            "The answer's score reaches the target; under it, evidence is missing "
            "or claims need revising."
        ),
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
            # Only the library is launched: fetch is a shared third-party
            # target the deployment joins to each run's endpoint (record 0046).
            # The seeding tool sets the target for the new run. The subject
            # (corpus, question and answer key) is not in the ledger: the
            # server holds it from its launch options, which the fingerprint
            # pins on resume.
            restore_skip_keys=frozenset({TARGET_SCORE_KEY}),
            prompts={name: _resource(f"prompts/{name}.txt") for name in _PROMPTS},
            progress_signal=AnswerScoreSignal(),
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
        return (NoEvidenceGate(), QuoteFailureGate())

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
