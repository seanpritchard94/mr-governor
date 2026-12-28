"""The data-science domain pack (plan 1.3, architecture 7.8).

``DataSciencePack`` is the ``DomainPack`` for GOVERNOR's data-science
workflow: the lifecycle (``lifecycle.yaml``), its prompts, the DS gates, the
engine policy, the progress signal, the memory policy, the ds-tools catalog
and its decision-model questions (``questions.yaml``). Engines and
workers load it through the ``governor.domain`` entry point ``data-science``.

ds-tools, the MCP server, lives beside the pack in this project (plan 1.2);
the pack never imports it, and reads its results only through the structured
fields in :mod:`~governor_data_science.pack.results`.
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from typing import Final

from pydantic import BaseModel, ConfigDict

from governor_core.engine.profile import EngineProfile, PhaseBrief
from governor_core.engine_policy import EnginePolicy
from governor_core.hooks import PhaseGate
from governor_core.lifecycle import GoalToolLists, LifecycleSchema, parse_lifecycle
from governor_core.memory import with_memory
from governor_core.memory_policy import MemoryPolicy
from governor_core.output_guard import OutputGuard
from governor_core.questions import QuestionCatalog, parse_question_catalog
from governor_core.registry import AdapterOptions, parse_options
from governor_core.telemetry import OutcomeTelemetry
from governor_data_science.pack.config import DsDomainConfig
from governor_data_science.pack.gates import RunawayFeGate, ScorecardGate
from governor_data_science.pack.memory import DsMemoryPolicy
from governor_data_science.pack.policy import DataScienceEnginePolicy
from governor_data_science.pack.progress import DsProgressSignal
from governor_data_science.pack.tools import DS_TOOLS_CATALOG, TARGET
from governor_data_science.telemetry import DsOutcomeTelemetry

__all__ = ["DOMAIN", "RESTORE_SKIP_KEYS", "DataSciencePack", "load"]

DOMAIN = "data-science"

OUTPUT_GUARD = OutputGuard(artifacts=("*.md", "*.txt", "*.json", "*.html"))
"""G6 (plan 6.5): every string of the outcome, and text artifacts such as a written
report. Data files (submissions, out-of-fold predictions) are not screened: they
hold predictions and row ids, and are too large to screen per run."""

RESTORE_SKIP_KEYS = frozenset(
    {
        # Set by the seeding tool for the new run (``RunConfig``).
        "_config_target_col",
        "_config_group_col",
        "_config_goal",
        "_config_target_metric",
        "_config_target_metric_supported",
        "_config_target_score",
        "_config_report_metrics",
        # Set by the start-up load and the launch options (plan 1.9).
        "_config_readme",
        "_config_results_dir",
        "_config_auxiliary_datasets",
        "_config_content_fingerprint",
    }
)
"""The ``_config_*`` keys a restore leaves alone, so the new run's configuration
wins. Tool state under the same prefix (``_config_resampled``,
``_config_augmented``, ``_config_log_transformed_cols``) comes back."""


def _read(relative: str) -> str:
    return resources.files(__package__).joinpath(relative).read_text(encoding="utf-8")


@cache
def _schema() -> LifecycleSchema:
    return parse_lifecycle(_read("lifecycle.yaml"))


@cache
def _questions() -> QuestionCatalog:
    return parse_question_catalog(_read("questions.yaml"), namespace=DOMAIN)


def _prompt_names(schema: LifecycleSchema, config: DsDomainConfig) -> set[str]:
    names = {phase.prompt for phase in schema.phases}
    for goal in config.goals.values():
        names.update(goal.prompts.values())
    return names


PHASE_BRIEFS: Final = {
    "EDA": PhaseBrief(
        purpose="Profile the datasets to guide every later phase.",
        exit_criteria="Every dataset profiled (shape, types, nulls, target) and correlations surveyed.",
    ),
    "Cleaning": PhaseBrief(
        purpose="Shape the raw data into one ready-to-engineer dataset.",
        exit_criteria="Auxiliary tables merged or added, types cast, nulls handled, open findings resolved.",
    ),
    "FeatureEngineering": PhaseBrief(
        purpose="Turn the cleaned dataset into a model-ready feature set.",
        exit_criteria="Every column numeric, bool or category, with no string columns left.",
    ),
    "Modeling": PhaseBrief(
        purpose="Fit quick baselines per model family to see whether the features can reach the target.",
        exit_criteria="Baselines fitted and scored; tuning and ensembling are left to Tuning.",
    ),
    "Tuning": PhaseBrief(
        purpose="Close the gap to the target metric by tuning, ensembling or final-data training.",
        exit_criteria="The best model improved and saved, with an ensemble when several families score alike.",
    ),
    "Evaluation": PhaseBrief(
        purpose="Assess the best model and decide whether it meets the target.",
        exit_criteria="The best model evaluated against the target metric.",
    ),
}
"""What each phase is for and when it is done, for the transition check (plan 5.5)."""


class DataSciencePack:
    def __init__(self) -> None:
        self._schema = _schema()
        self._config = self._schema.domain_config_as(DsDomainConfig)
        self._profile = EngineProfile(
            # ds-tools, and memory-service, which the engine role uses (plan 4.1).
            tool_catalog=with_memory(DS_TOOLS_CATALOG),
            tool_servers=(TARGET,),
            checkpoint_target=TARGET,
            restore_skip_keys=RESTORE_SKIP_KEYS,
            prompts={name: _read(name) for name in _prompt_names(self._schema, self._config)},
            goal_prompts={goal: dict(c.prompts) for goal, c in self._config.goals.items()},
            progress_signal=DsProgressSignal(),
            phase_briefs=PHASE_BRIEFS,
        )
        # Read now, so a broken or re-edited questions file fails at load.
        self._questions = _questions()

    @property
    def name(self) -> str:
        return self._schema.domain

    @property
    def config(self) -> DsDomainConfig:
        return self._config

    def lifecycle(self) -> LifecycleSchema:
        return self._schema

    def goal_tool_lists(self, schema: LifecycleSchema) -> GoalToolLists:
        return schema.domain_config_as(DsDomainConfig).goal_tool_lists()

    def engine_policy(self) -> EnginePolicy:
        return DataScienceEnginePolicy(self._schema, self._config)

    def phase_gates(self) -> tuple[PhaseGate, ...]:
        return (RunawayFeGate(), ScorecardGate())

    def engine_profile(self) -> EngineProfile:
        return self._profile

    def outcome_telemetry(self) -> OutcomeTelemetry:
        return DsOutcomeTelemetry()

    def memory_policy(self) -> MemoryPolicy:
        return DsMemoryPolicy()

    def questions(self) -> QuestionCatalog:
        """GOVERNOR's ``transition-justified`` and ``directive-applied`` judges as questions."""
        return self._questions

    def output_guard(self) -> OutputGuard:
        """G6 (plan 6.5): the outcome, and every text artifact (not data files)."""
        return OUTPUT_GUARD

    def prompt(self, phase: str, goal: str | None = None) -> str:
        """The phase's prompt, or the goal's override for it (GOVERNOR's ``specialist_prompts``).

        The engine picks the same text from the profile's ``goal_prompts``.
        """
        name = self._profile.phase_prompt_name(phase, self._schema.get_phase(phase).prompt, goal)
        return self._profile.prompt_text(name)


class _NoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


def load(options: AdapterOptions) -> DataSciencePack:
    """The ``governor.domain`` entry point. The pack takes no options."""
    parse_options(_NoOptions, options)
    return DataSciencePack()
