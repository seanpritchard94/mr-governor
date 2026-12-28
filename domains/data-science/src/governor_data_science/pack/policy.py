"""The DS engine policy (plan 1.3): GOVERNOR's data-science actions, out of the engine.

- ``preflight``: :mod:`~governor_data_science.pack.preflight`.
- ``on_phase_start``: the context providers (:mod:`~governor_data_science.pack.context`),
  the Modeling iteration key (``set_modeling_iteration``) and the resample
  undo before Tuning (``restore_unresampled_split`` on a forward entry).
- ``on_phase_end``, in this order: the early-backtrack directive (a target
  metric that never evaluated), the wide-dataset override after Cleaning, the
  past-peak forward redirect with its FE-budget guard, the Modeling-exit
  archive (``archive_iteration_best_model``, ``persist_oofs``), and last the
  resample rule on every backtrack exit.
- ``finalize``: the last-chance blend when the backtrack cap stopped the
  run, the final metric refresh against ``best_model``, and the DS outcome.

Between-phase actions keep GOVERNOR's best-effort handling: a failed call is
logged and skipped. A gateway denial is still recorded by the engine's tool
facade and fails the run after the hook (architecture 7.8). GOVERNOR's global
stagnation and plateau halts are the engine's (1.4), over the progress signal,
so ``should_halt`` adds nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from governor_core.engine.profile import CANCEL_JOBS, OPEN_VISIT
from governor_core.engine.progress import PLATEAU_CEILING
from governor_core.engine.run import LOOP_GUARD
from governor_core.engine_policy import (
    FinalizeContext,
    Halt,
    HaltContext,
    HaltReason,
    PhaseEndContext,
    PhaseEndResult,
    PhaseStartContext,
    PhaseStartResult,
    PreflightContext,
    PreflightResult,
    Proceed,
    VisitRecord,
)
from governor_core.engine_tools import EngineTools
from governor_core.lifecycle import LifecycleSchema
from governor_core.policy.names import QualifiedTool
from governor_core.types.directives import BacktrackDirective
from governor_core.types.json import JsonObject
from governor_core.types.messages import Section
from governor_core.types.tools import ToolResult
from governor_data_science.pack import preflight as pf
from governor_data_science.pack.config import AUTO_GOAL, DsDomainConfig, DsRunParameters
from governor_data_science.pack.context import (
    data_size_section,
    readme_sections,
    run_config_sections,
)
from governor_data_science.pack.directives import apply_resample_rule
from governor_data_science.pack.gates import SCORED_PHASES
from governor_data_science.pack.memory import memory_scope
from governor_data_science.pack.metrics import better
from governor_data_science.pack.outcome import DsOutcome, best_seen_metrics
from governor_data_science.pack.progress import DsProgressSignal
from governor_data_science.pack.results import DatasetListing, parse
from governor_data_science.pack.runconfig import RunConfig
from governor_data_science.pack.scorecard import is_past_peak
from governor_data_science.pack.tools import TARGET, Tool

__all__ = [
    "DECLARED_TOOLS",
    "FE_BUDGET_MAX_CYCLES",
    "DataScienceEnginePolicy",
    "iteration_slot",
]

_log = logging.getLogger(__name__)

FE_BUDGET_MAX_CYCLES: Final = 5
"""Visits of a scored phase before the past-peak redirect may fire while still improving."""

ANOTHER_PASS: Final = "another_pass"
"""Cleaning's trigger back to itself, which the wide-dataset guard overrides to."""

_BACKTRACK_CAP_HALTS: Final = frozenset({LOOP_GUARD, PLATEAU_CEILING})
"""The termination reasons of a backtrack-cap halt (the engine reports a cap
hit at a plateau as ``plateau_ceiling``), which get the last-chance blend."""

DECLARED_TOOLS: Final = frozenset(
    {
        Tool.INSPECT_DATASET,
        Tool.CHECK_METRIC,
        Tool.GET_CAPABILITIES,
        Tool.SEED_RUN_CONFIG,
        Tool.GET_CONFIG,
        Tool.GET_LEDGER_VALUE,
        Tool.SET_MODELING_ITERATION,
        Tool.ARCHIVE_ITERATION_BEST_MODEL,
        Tool.PERSIST_OOFS,
        Tool.RESTORE_UNRESAMPLED_SPLIT,
        Tool.LIST_DATASETS,
        Tool.BLEND_ITERATION_MODELS,
        Tool.CALC_METRICS,
        Tool.GET_JOB_STATUS,
    }
)
"""Every tool a hook calls; the engine role ``ds.engine`` is built from these."""

_OPEN_VISIT: Final = QualifiedTool(target=TARGET, tool=OPEN_VISIT)
_CANCEL_JOBS: Final = QualifiedTool(target=TARGET, tool=CANCEL_JOBS)
_EVAL_TOOLS: Final = frozenset({str(Tool.CALC_METRICS), str(Tool.CALC_FORECAST_METRICS)})
MODELING: Final = "Modeling"
TUNING: Final = "Tuning"
CLEANING: Final = "Cleaning"


def iteration_slot(n: int) -> str:
    """The ledger slot a Modeling visit's best model is archived to."""
    return f"_iteration_best_model_{n}"


class _LedgerValue(BaseModel):
    """``get_ledger_value``'s structured content; ``value`` is ``None`` for a missing key."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    value: JsonValue = None


class _Readme(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    text: str = ""
    path: str | None = None


class _HistoricBest(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    target_metric: str | None = None
    target_score: float | None = None


def _visits(history: Sequence[VisitRecord], phase: str) -> int:
    return sum(1 for record in history if record.phase == phase)


def run_fingerprint(content: str, config: RunConfig) -> str:
    """The checkpoint-selection fingerprint: the dataset's content and the run's configuration.

    GOVERNOR matched on the content alone and restored every ledger key, old
    configuration included. Here a restore keeps the new run's configuration
    (``RESTORE_SKIP_KEYS``), so a checkpoint is resumable only by a run with
    the same target, metric, group column and target score; otherwise scores
    on one metric would be compared with another's.
    """
    shape = {
        "target_col": config.target_col,
        "group_col": config.group_col,
        "metric": config.metric,
        "target_score": config.target_score,
    }
    digest = hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()[:16]
    return f"{content}+{digest}"


class DataScienceEnginePolicy:
    def __init__(self, schema: LifecycleSchema, config: DsDomainConfig) -> None:
        self._schema = schema
        self._config = config
        self._progress = DsProgressSignal()

    @property
    def declared_tools(self) -> frozenset[QualifiedTool]:
        return DECLARED_TOOLS

    # ----- tool helpers ---------------------------------------------------------

    async def _call(
        self, tools: EngineTools, tool: QualifiedTool, arguments: JsonObject | None = None
    ) -> ToolResult | None:
        """Best effort, as GOVERNOR: ``None`` on any failure (a denial is still recorded)."""
        try:
            result = await tools.call(tool, arguments)
        except Exception:
            _log.warning("Engine call %s failed; skipping it.", tool, exc_info=True)
            return None
        if result.is_error:
            _log.warning("Engine call %s returned an error: %.200s", tool, result.text)
            return None
        return result

    async def _ledger(self, tools: EngineTools, key: str) -> JsonValue:
        result = await self._call(tools, Tool.GET_LEDGER_VALUE, {"key": key})
        found = parse(_LedgerValue, result.structured_content) if result else None
        return found.value if found else None

    async def _run_config(self, tools: EngineTools) -> RunConfig | None:
        result = await self._call(tools, Tool.GET_CONFIG)
        if result is None or result.structured_content is None:
            return None
        # The MCP kit puts every tool's message in its structured content too
        # (record 0006), and RunConfig forbids unknown keys, so drop it first.
        content = {k: v for k, v in result.structured_content.items() if k != "message"}
        return parse(RunConfig, content)

    # ----- preflight -------------------------------------------------------------

    async def preflight(self, context: PreflightContext) -> PreflightResult:
        try:
            params = DsRunParameters.model_validate(context.parameters)
        except ValidationError as err:
            return Halt(reason=pf.HALT_BAD_PARAMETERS, detail={"errors": str(err)})
        goals = self._config.goals
        if params.goal != AUTO_GOAL and params.goal not in goals:
            return Halt(
                reason=pf.HALT_UNKNOWN_GOAL,
                detail={"goal": params.goal, "valid": [*sorted(goals), AUTO_GOAL]},
            )

        tools = context.tools
        result = await tools.call(Tool.INSPECT_DATASET, {"target_col": params.target_col})
        inspection = (
            None if result.is_error else parse(pf.DatasetInspection, result.structured_content)
        )
        if inspection is None:
            return Halt(reason=pf.HALT_INSPECTION_FAILED, detail={"message": result.text[:500]})
        if params.group_col is not None and params.group_col not in inspection.columns:
            return Halt(
                reason=pf.HALT_GROUP_NOT_FOUND,
                detail={"group_col": params.group_col, "columns": list(inspection.columns)},
            )
        if params.target_col not in inspection.columns:
            return Halt(
                reason=pf.HALT_TARGET_NOT_FOUND,
                detail={"target_col": params.target_col, "columns": list(inspection.columns)},
            )

        goal = params.goal
        if goal == AUTO_GOAL:
            # GOVERNOR's default when the target cannot be read.
            goal = pf.infer_goal(inspection.target) or "classification"
        goal_config = goals[goal]

        if goal_config.requires_capability:
            caps = await tools.call(Tool.GET_CAPABILITIES)
            found = None if caps.is_error else parse(pf.Capabilities, caps.structured_content)
            if found is None or goal_config.requires_capability not in found.capabilities:
                return Halt(
                    reason=pf.HALT_MISSING_CAPABILITY,
                    detail={"goal": goal, "capability": goal_config.requires_capability},
                )

        metric = params.metric or goal_config.default_metric
        target_score = (
            params.target_score
            if params.target_score is not None
            else goal_config.default_target_score
        )
        check = await tools.call(Tool.CHECK_METRIC, {"metric": metric})
        verdict = None if check.is_error else parse(pf.MetricCheck, check.structured_content)
        if verdict is None or not verdict.supported:
            return Halt(reason=pf.HALT_METRIC_UNSUPPORTED, detail={"metric": metric})

        config = RunConfig(
            target_col=params.target_col,
            group_col=params.group_col,
            goal=goal,
            metric=metric,
            metric_supported=True,
            target_score=target_score,
            report_metrics=goal_config.effective_report_metrics(),
        )
        seeded = await tools.call(Tool.SEED_RUN_CONFIG, config.as_arguments())
        if seeded.is_error:
            return Halt(reason="seeding_failed", detail={"message": seeded.text[:500]})
        return Proceed(
            goal=goal,
            fingerprint=run_fingerprint(inspection.fingerprint, config),
            memory_scope=memory_scope(inspection, params.dataset_id),
        )

    # ----- phase start ------------------------------------------------------------

    async def on_phase_start(self, context: PhaseStartContext) -> PhaseStartResult:
        tools = context.tools
        sections: list[Section] = []
        readme = parse(_Readme, _as_object(await self._ledger(tools, "_config_readme")))
        if readme is not None:
            sections.extend(readme_sections(readme.text, readme.path))
        config = await self._run_config(tools)
        if config is not None:
            sections.extend(run_config_sections(config))
        listing = await self._call(tools, Tool.LIST_DATASETS)
        size = data_size_section(
            parse(DatasetListing, listing.structured_content) if listing else None
        )
        if size is not None:
            sections.append(size)

        if context.phase == MODELING:
            n = _visits(context.history, MODELING) + 1
            await self._call(tools, Tool.SET_MODELING_ITERATION, {"iteration": n})
        if (
            context.phase == TUNING
            and context.history
            and context.history[-1].trigger == self._schema.success_trigger
        ):
            # Synthetic minority rows from resample leak across the OOF folds
            # of stack_models and blend_models, so a forward entry into Tuning
            # starts from an unresampled split. The tool is a no-op without one.
            await self._call(tools, Tool.RESTORE_UNRESAMPLED_SPLIT)
        return PhaseStartResult(sections=tuple(sections))

    # ----- phase end ------------------------------------------------------------------

    async def on_phase_end(self, context: PhaseEndContext) -> PhaseEndResult:
        tools = context.tools
        trigger = context.trigger
        directive = context.outcome.directive
        clear = False
        reasons: list[str] = []
        cached: list[RunConfig | None] = []

        async def config() -> RunConfig | None:
            # Read once, and only by the checks that get far enough to need it.
            if not cached:
                cached.append(await self._run_config(tools))
            return cached[0]

        trigger, directive, reason = await self._early_backtrack(
            context, config, trigger, directive
        )
        reasons += reason
        trigger, directive, reason = await self._wide_dataset(context, trigger, directive)
        reasons += reason
        trigger, redirected, reason = await self._past_peak_redirect(context, config, trigger)
        reasons += reason
        if redirected:
            directive, clear = None, True

        if context.phase == MODELING:
            n = _visits(context.history, MODELING) + 1
            await self._call(tools, Tool.ARCHIVE_ITERATION_BEST_MODEL, {"slot": iteration_slot(n)})
            await self._call(tools, Tool.PERSIST_OOFS)

        if trigger != self._schema.success_trigger:
            augmented = apply_resample_rule(directive, context.tool_events)
            if augmented != directive:
                directive, clear = augmented, False
                reasons.append("resample rule: stack_models refused a resampled split")

        own = context.outcome.directive
        return PhaseEndResult(
            trigger=trigger if trigger != context.trigger else None,
            directive=directive if (directive is not None and directive != own) else None,
            clear_directive=clear and own is not None,
            reason="; ".join(reasons),
        )

    async def _early_backtrack(
        self,
        context: PhaseEndContext,
        run_config: Callable[[], Awaitable[RunConfig | None]],
        trigger: str,
        directive: BacktrackDirective | None,
    ) -> tuple[str, BacktrackDirective | None, list[str]]:
        """A phase that evaluated models while the target metric never evaluated backtracks.

        GOVERNOR's early-backtrack guard. It overrides only to a ``data_issue``
        the phase declares (GOVERNOR's Evaluation, which has none, ended the
        run with ``invalid_transition`` instead).
        """
        called_eval = any(e.tool in _EVAL_TOOLS for e in context.tool_events)
        if not called_eval or trigger == "data_issue" or "data_issue" not in context.triggers:
            return trigger, directive, []
        config = await run_config()
        if config is None:
            return trigger, directive, []
        if await self._ledger(context.tools, "_target_metric_ever_computed") is True:
            return trigger, directive, []
        metric = config.metric
        if directive is None:
            directive = BacktrackDirective(
                hypothesis=(
                    f"calc_metrics reported {metric}=N/A on every model in this phase. Most "
                    "common cause: the held-out test split has too few minority-class samples "
                    "for the target metric to evaluate (e.g. a non-stratified resample left "
                    "~0-4 positives in test)."
                ),
                required_tools=frozenset({Tool.GET_STATS, Tool.RESAMPLE}),
                rationale=(
                    "Verify the test-set class balance with get_stats on test_data, then call "
                    "resample (stratified by default) so the held-out split retains enough "
                    f"minority samples for {metric} to compute. If the metric is structurally "
                    "unsupported by the report pipeline, change the metric instead of looping "
                    "further."
                ),
            )
        return "data_issue", directive, [f"early backtrack: {metric} never evaluated"]

    async def _wide_dataset(
        self, context: PhaseEndContext, trigger: str, directive: BacktrackDirective | None
    ) -> tuple[str, BacktrackDirective | None, list[str]]:
        """Cleaning that leaves more columns than rows gets another pass.

        GOVERNOR overrode to ``below_threshold``, which its Cleaning phase did
        not declare, so the run ended with ``invalid_transition``. The pack's
        Cleaning declares :data:`ANOTHER_PASS` back to itself, the pass GOVERNOR
        meant (not ``below_threshold``, which the engine's stagnation check
        counts as a barren trip), and the guard does nothing in a lifecycle
        without that edge:
        the directive needs ``drop_columns``, which only Cleaning's role holds
        among the phases before it.
        """
        if (
            context.phase != CLEANING
            or trigger != self._schema.success_trigger
            or ANOTHER_PASS not in context.triggers
        ):
            return trigger, directive, []
        result = await self._call(context.tools, Tool.LIST_DATASETS)
        listing = parse(DatasetListing, result.structured_content) if result else None
        for ds in listing.datasets if listing else ():
            if ds.name.startswith("_") or ds.cols <= ds.rows:
                continue
            wide = BacktrackDirective(
                hypothesis=(
                    f"Cleaning left a dataset with {ds.cols} columns vs {ds.rows} rows; the "
                    "feature space is too wide for stable modeling. Drop redundant "
                    "rolling-window sizes, near-duplicate composite features, and per-round "
                    "sub-window columns to bring the column count well below the row count."
                ),
                required_tools=frozenset({Tool.DROP_COLUMNS}),
                rationale=(
                    "Use drop_columns aggressively on redundant feature groups until column "
                    "count is below row count."
                ),
            )
            return ANOTHER_PASS, wide, [f"wide dataset: {ds.cols} cols > {ds.rows} rows"]
        return trigger, directive, []

    async def _past_peak_redirect(
        self,
        context: PhaseEndContext,
        run_config: Callable[[], Awaitable[RunConfig | None]],
        trigger: str,
    ) -> tuple[str, bool, list[str]]:
        """Turn the scorecard's past-peak exit into a forward step, unless FE is still paying off.

        From GOVERNOR's scorecard hard gate: past the all-time peak, the
        success target (preferably not yet visited) is likelier to lift the
        plateau than another FE pass. The FE-budget guard keeps the backtrack
        while the phase has had fewer than :data:`FE_BUDGET_MAX_CYCLES`
        visits and this visit beat the previous one.
        """
        if (
            context.outcome.exited_by != "ds.scorecard"
            or trigger != "below_threshold"
            or context.phase not in SCORED_PHASES
        ):
            return trigger, False, []
        config = await run_config()
        if config is None:
            return trigger, False, []
        measured = self._progress.measure(context.tool_events)
        if measured is None or measured[0] != config.metric:
            return trigger, False, []
        historic = parse(
            _HistoricBest, _as_object(await self._ledger(context.tools, "_historic_best_config"))
        )
        if (
            historic is None
            or historic.target_metric != config.metric
            or historic.target_score is None
        ):
            return trigger, False, []
        metric, visit_best = measured
        past_peak = is_past_peak(metric, visit_best, historic.target_score)
        forward = self._success_target(context.phase)
        if not past_peak or forward is None:
            return trigger, False, []
        cycles = _visits(context.history, context.phase) + 1
        prior = next(
            (
                r.score
                for r in reversed(context.history)
                if r.phase == context.phase and r.score is not None
            ),
            None,
        )
        if (
            cycles < FE_BUDGET_MAX_CYCLES
            and prior is not None
            and better(visit_best, prior, metric)
        ):
            return (
                trigger,
                False,
                [
                    f"past peak, but FE-budget guard keeps the backtrack (cycle {cycles}/"
                    f"{FE_BUDGET_MAX_CYCLES}, this visit {visit_best:.4f} beats {prior:.4f})"
                ],
            )
        return (
            self._schema.success_trigger,
            True,
            [
                f"past-peak forward redirect to {forward} ({metric} peak "
                f"{historic.target_score:.4f}, this visit {visit_best:.4f})"
            ],
        )

    def _success_target(self, phase: str) -> str | None:
        for transition in self._schema.get_phase(phase).transitions:
            if transition.on == self._schema.success_trigger:
                return transition.target
        return None

    # ----- halt and finalize --------------------------------------------------------

    def should_halt(self, context: HaltContext) -> HaltReason | None:
        return None

    async def finalize(self, context: FinalizeContext) -> JsonObject:
        tools = context.tools
        config = await self._run_config(tools)
        # blend_iteration_models and calc_metrics are agent tools that write, so
        # the kit's visit fence refuses them between visits (record 0006).
        # Finalize runs after the last visit closed: it opens one of its own,
        # numbered after every phase visit, and closes it before returning.
        visit = len(context.history)
        opened = await self._call(
            tools, _OPEN_VISIT, {"visit": visit, "sub": f"{context.run_id}/finalize"}
        )
        try:
            await self._finalize_writes(tools, context, config)
        finally:
            if opened is not None:
                await self._call(tools, _CANCEL_JOBS, {"visit": visit})
        stale = await self._ledger(tools, "_best_model_stale_reason")
        stale_reason = stale if isinstance(stale, str) and stale else None
        metrics = await self._ledger(tools, "metrics")
        outcome = DsOutcome.from_ledger(
            metrics=_as_object(metrics),
            best_model_score=await self._ledger(tools, "_best_model_score"),
            best_model_metric=await self._ledger(tools, "_best_model_metric"),
            best_model_stale_reason=stale_reason,
            best_config=_as_object(await self._ledger(tools, "_best_config")),
            historic_best_config=_as_object(await self._ledger(tools, "_historic_best_config")),
            target_metric_ever_computed=await self._ledger(tools, "_target_metric_ever_computed")
            is True,
            config=config,
            best_seen=best_seen_metrics(context.tool_events),
        )
        return outcome.model_dump(mode="json")

    async def _finalize_writes(
        self, tools: EngineTools, context: FinalizeContext, config: RunConfig | None
    ) -> None:
        if context.termination_reason in _BACKTRACK_CAP_HALTS and config is not None:
            # The last-chance blend: the iteration archive would otherwise be
            # discarded unblended when the run never reached Tuning.
            await self._call(tools, Tool.RESTORE_UNRESAMPLED_SPLIT)
            await self._call(tools, Tool.BLEND_ITERATION_MODELS, {"target_col": config.target_col})

        stale = await self._ledger(tools, "_best_model_stale_reason")
        stale_reason = stale if isinstance(stale, str) and stale else None
        best_model = await self._ledger(tools, "best_model")
        if best_model and stale_reason is None and config is not None:
            # One consistent evaluation of best_model for every reported metric,
            # against the column it was trained on. GOVERNOR scanned the fits'
            # arguments for it (_detect_target_col_from_phases), because Cleaning
            # can derive a new target (binarize_target); here ds-tools records it
            # with best_model, and the configured column is the fallback.
            trained = await self._ledger(tools, "_best_model_target_col")
            target_col = trained if isinstance(trained, str) and trained else config.target_col
            await self._call(
                tools, Tool.CALC_METRICS, {"model": "best_model", "target_col": target_col}
            )


def _as_object(value: JsonValue) -> JsonObject | None:
    return value if isinstance(value, dict) else None
