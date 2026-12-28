"""The DS pack's ``domain_config`` and run parameters (plan 1.3).

:class:`DsDomainConfig` replaces GOVERNOR's ``GoalConfig``, which the core no
longer knows: the goals' tool lists, default metric and target score,
``report_metrics`` and per-goal prompt overrides. :class:`DsRunParameters` are
the options GOVERNOR's ``governor`` command took for the dataset, which a run
submission now carries for ``preflight``.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from governor_core.lifecycle import GoalToolLists

__all__ = ["AUTO_GOAL", "DsDomainConfig", "DsRunParameters", "GoalConfig"]

AUTO_GOAL = "auto"
"""Infer classification or regression from the target column."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GoalConfig(_Strict):
    default_metric: str = Field(min_length=1)
    default_target_score: float | None = None
    """Only for scale-free metrics; regression and forecasting leave it unset."""
    report_metrics: tuple[str, ...] = ()
    """Reported at fit time; the first is the target. Empty means ``(default_metric,)``."""
    modeling_tools: tuple[str, ...]
    tuning_tools: tuple[str, ...] = ()
    evaluation_tools: tuple[str, ...]
    prompts: Mapping[str, str] = {}
    """Phase id to a prompt path that replaces the phase's own for this goal."""
    requires_capability: str | None = None
    """An optional ds-tools capability the goal needs (``forecasting``)."""

    def effective_report_metrics(self) -> tuple[str, ...]:
        return self.report_metrics or (self.default_metric,)


class DsDomainConfig(_Strict):
    goals: Mapping[str, GoalConfig] = Field(min_length=1)

    def goal_tool_lists(self) -> GoalToolLists:
        return {
            name: {
                "modeling_tools": goal.modeling_tools,
                "tuning_tools": goal.tuning_tools,
                "evaluation_tools": goal.evaluation_tools,
            }
            for name, goal in self.goals.items()
        }


class DsRunParameters(_Strict):
    """What a DS run is asked to do (GOVERNOR's ``--target``, ``--goal`` and so on)."""

    target_col: str = Field(min_length=1)
    goal: str = AUTO_GOAL
    metric: str | None = Field(default=None, min_length=1)
    target_score: float | None = None
    group_col: str | None = Field(default=None, min_length=1)
    dataset_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,128}$")
    """Overrides the memory scope (the schema hash), as GOVERNOR's ``--dataset-id``
    design says, to carry history across a schema change (plan 4.2)."""
