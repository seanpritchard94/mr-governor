"""The data-science domain pack (plan 1.3, architecture 7.8).

``DataSciencePack`` is the ``DomainPack`` for GOVERNOR's data-science
workflow: the lifecycle (``lifecycle.yaml``), its prompts, the DS gates, the
engine policy, the progress signal and the ds-tools catalog. Engines and
workers load it through the ``governor.domain`` entry point ``data-science``.

ds-tools, the MCP server, lives beside the pack in this project (plan 1.2);
the pack never imports it, and reads its results only through the structured
fields in :mod:`~governor_data_science.pack.results`.
"""

from __future__ import annotations

from functools import cache
from importlib import resources

from pydantic import BaseModel, ConfigDict

from governor_core.engine_policy import EnginePolicy
from governor_core.hooks import PhaseGate
from governor_core.lifecycle import GoalToolLists, LifecycleSchema, parse_lifecycle
from governor_core.policy.catalog import ToolCatalog
from governor_core.progress import ProgressSignal
from governor_core.registry import AdapterOptions, parse_options
from governor_data_science.pack.config import DsDomainConfig
from governor_data_science.pack.gates import RunawayFeGate, ScorecardGate
from governor_data_science.pack.policy import DataScienceEnginePolicy
from governor_data_science.pack.progress import DsProgressSignal
from governor_data_science.pack.tools import DS_TOOLS_CATALOG

__all__ = ["DOMAIN", "DataSciencePack", "load"]

DOMAIN = "data-science"


def _read(relative: str) -> str:
    return resources.files(__package__).joinpath(relative).read_text(encoding="utf-8")


@cache
def _schema() -> LifecycleSchema:
    return parse_lifecycle(_read("lifecycle.yaml"))


class DataSciencePack:
    def __init__(self) -> None:
        self._schema = _schema()
        self._config = self._schema.domain_config_as(DsDomainConfig)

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

    def prompt(self, phase: str, goal: str | None = None) -> str:
        """The phase's prompt, or the goal's override for it (GOVERNOR's ``specialist_prompts``)."""
        path = self._schema.get_phase(phase).prompt
        goal_config = self._config.goals.get(goal) if goal else None
        if goal_config is not None:
            path = goal_config.prompts.get(phase, path)
        return _read(path)

    def tool_catalog(self) -> ToolCatalog:
        return DS_TOOLS_CATALOG

    def progress_signal(self) -> ProgressSignal | None:
        return DsProgressSignal()


class _NoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


def load(options: AdapterOptions) -> DataSciencePack:
    """The ``governor.domain`` entry point. The pack takes no options."""
    parse_options(_NoOptions, options)
    return DataSciencePack()
