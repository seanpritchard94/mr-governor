"""Every data-science tool ds-tools serves, and how each one runs.

The 73 tools of GOVERNOR's ``_TOOL_TABLE``, each with its parameter model,
its description (``_TOOL_DESCRIPTIONS``) and its mode:

- :attr:`Mode.CHILD`: the long fits and searches (GOVERNOR's ``_SLOW_TOOLS``
  less the three below) run as jobs in the MCP kit's spawned child process,
  which the kit kills on cancel (decision record 0005);
- :attr:`Mode.THREAD`: ``optimize_threshold``, ``resample`` and
  ``build_augmented_split``, short slow tools that mostly move data, run as
  thread jobs;
- :attr:`Mode.ENGINE`: ``restore_unresampled_split`` and
  ``archive_iteration_best_model``, which only the engine calls between
  phases, are engine-only;
- :attr:`Mode.READ`: ``list_datasets``, which the engine policy also calls
  between visits (its phase-start data-size section and the wide-dataset
  guard), answers inline and unfenced, so the kit refuses any write it makes;
- :attr:`Mode.INLINE`: everything else answers inline.

GOVERNOR's ``call_tool`` dispatcher and ``list_phase_tools`` are gone: each
tool is a native MCP tool, and roles decide who may call it.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from governor_ds_tools import schemas as s
from governor_ds_tools.descriptions import TOOL_DESCRIPTIONS
from governor_ds_tools.ledger import Ledger
from governor_ds_tools.results import ToolResult

from governor_ds_tools.tools import archive
from governor_ds_tools.tools import classification
from governor_ds_tools.tools import cleaning
from governor_ds_tools.tools import eda
from governor_ds_tools.tools import evaluation
from governor_ds_tools.tools import feature_eng
from governor_ds_tools.tools import forecasting

__all__ = ["TOOLS", "TOOLS_BY_NAME", "TOOLS_BY_PARAMS", "DsTool", "Mode"]

# Any: each tool function takes its own parameter model.
type ToolFunction = Callable[..., Awaitable[ToolResult]]


class Mode(StrEnum):
    INLINE = "inline"
    READ = "read"
    THREAD = "thread"
    CHILD = "child"
    ENGINE = "engine"


@dataclass(frozen=True, slots=True)
class DsTool:
    """One tool: its name, function, parameter model and mode."""

    name: str
    fn: ToolFunction
    params: type[s.ToolParams]
    mode: Mode

    @property
    def description(self) -> str:
        return TOOL_DESCRIPTIONS[self.name]

    @property
    def takes_progress(self) -> bool:
        """GOVERNOR's convention: a tool that reports progress takes ``progress_cb``."""
        return "progress_cb" in inspect.signature(self.fn).parameters

    async def run(self, ledger: Ledger, params: Any, progress: Callable[[str], None]) -> ToolResult:
        # Any: params is this tool's own model, checked by the caller.
        if self.takes_progress:
            return await self.fn(ledger, params, progress_cb=progress)
        return await self.fn(ledger, params)


_C, _T, _E, _I = Mode.CHILD, Mode.THREAD, Mode.ENGINE, Mode.INLINE

TOOLS: tuple[DsTool, ...] = (
    DsTool("list_datasets", eda.list_datasets, s.ListDatasetsParams, Mode.READ),
    DsTool("get_stats", eda.get_stats, s.GetStatsParams, _I),
    DsTool("plot_corr", eda.plot_corr, s.PlotCorrParams, _I),
    DsTool("detect_sentinels", eda.detect_sentinels, s.DetectSentinelsParams, _I),
    DsTool(
        "diagnose_train_test_split",
        eda.diagnose_train_test_split,
        s.DiagnoseTrainTestSplitParams,
        _I,
    ),
    DsTool("impute_nulls", cleaning.impute_nulls, s.ImputeNullsParams, _I),
    DsTool("impute_knn", cleaning.impute_knn, s.ImputeKnnParams, _I),
    DsTool("replace_values", cleaning.replace_values, s.ReplaceValuesParams, _I),
    DsTool("winsorize_columns", cleaning.winsorize_columns, s.WinsorizeColumnsParams, _I),
    DsTool(
        "add_percentile_indicator",
        cleaning.add_percentile_indicator,
        s.AddPercentileIndicatorParams,
        _I,
    ),
    DsTool("drop_columns", cleaning.drop_columns, s.DropColsParams, _I),
    DsTool("binarize_target", cleaning.binarize_target, s.BinarizeTargetParams, _I),
    DsTool("cast_dtype", cleaning.cast_dtype, s.CastDtypeParams, _I),
    DsTool("concat_train_test", cleaning.concat_train_test, s.ConcatTrainTestParams, _I),
    DsTool(
        "augment_with_external", cleaning.augment_with_external, s.AugmentWithExternalParams, _I
    ),
    DsTool("split_off_unlabelled", cleaning.split_off_unlabelled, s.SplitOffUnlabelledParams, _I),
    DsTool("re_concat", cleaning.re_concat, s.ReConcatParams, _I),
    DsTool("one_hot_encode", feature_eng.one_hot_encode, s.OneHotEncodeParams, _I),
    DsTool(
        "create_interaction_term",
        feature_eng.create_interaction_term,
        s.CreateInteractionTermParams,
        _I,
    ),
    DsTool(
        "create_formula_column", feature_eng.create_formula_column, s.CreateFormulaColumnParams, _I
    ),
    DsTool(
        "add_polynomial_features",
        feature_eng.add_polynomial_features,
        s.AddPolynomialFeaturesParams,
        _I,
    ),
    DsTool("add_binned_feature", feature_eng.add_binned_feature, s.AddBinnedFeatureParams, _I),
    DsTool(
        "add_missing_indicator", feature_eng.add_missing_indicator, s.AddMissingIndicatorParams, _I
    ),
    DsTool("scale_features", feature_eng.scale_features, s.ScaleFeaturesParams, _I),
    DsTool("label_encode", feature_eng.label_encode, s.LabelEncodeParams, _I),
    DsTool("target_encode", feature_eng.target_encode, s.TargetEncodeParams, _I),
    DsTool("frequency_encode", feature_eng.frequency_encode, s.FrequencyEncodeParams, _I),
    DsTool(
        "extract_date_features", feature_eng.extract_date_features, s.ExtractDateFeaturesParams, _I
    ),
    DsTool("add_lag_features", feature_eng.add_lag_features, s.AddLagFeaturesParams, _I),
    DsTool("add_trend_features", feature_eng.add_trend_features, s.AddTrendFeaturesParams, _I),
    DsTool("log_transform", feature_eng.log_transform, s.LogTransformParams, _I),
    DsTool("merge_datasets", feature_eng.merge_datasets, s.MergeDatasetsParams, _I),
    DsTool("aggregate_dataset", feature_eng.aggregate_dataset, s.AggregateDatasetParams, _I),
    DsTool("add_group_stats", feature_eng.add_group_stats, s.AddGroupStatsParams, _I),
    DsTool("resample", feature_eng.resample, s.ResampleParams, _T),
    DsTool(
        "build_augmented_split", feature_eng.build_augmented_split, s.BuildAugmentedSplitParams, _T
    ),
    DsTool(
        "restore_unresampled_split",
        feature_eng.restore_unresampled_split,
        s.RestoreUnresampledSplitParams,
        _E,
    ),
    DsTool("fit_xgboost", classification.fit_xgboost, s.FitXgboostParams, _C),
    DsTool("fit_lightgbm", classification.fit_lightgbm, s.FitLightgbmParams, _C),
    DsTool("fit_catboost", classification.fit_catboost, s.FitCatboostParams, _C),
    DsTool("fit_random_forest", classification.fit_random_forest, s.FitRandomForestParams, _C),
    DsTool("fit_seed_ensemble", classification.fit_seed_ensemble, s.FitSeedEnsembleParams, _C),
    DsTool("fit_decision_tree", classification.fit_decision_tree, s.FitDecisionTreeParams, _C),
    DsTool("fit_histgb", classification.fit_histgb, s.FitHistGBParams, _C),
    DsTool("fit_knn", classification.fit_knn, s.FitKNNParams, _C),
    DsTool(
        "fit_logistic_regression",
        classification.fit_logistic_regression,
        s.FitLogisticRegressionParams,
        _C,
    ),
    DsTool("fit_mlp", classification.fit_mlp, s.FitMLPParams, _C),
    DsTool("fit_realmlp", classification.fit_realmlp, s.FitRealMLPParams, _C),
    DsTool("fit_tabm", classification.fit_tabm, s.FitTabMParams, _C),
    DsTool(
        "fit_linear_regression",
        classification.fit_linear_regression,
        s.FitLinearRegressionParams,
        _C,
    ),
    DsTool("grid_search", classification.grid_search, s.GridSearchParams, _C),
    DsTool("optuna_search", classification.optuna_search, s.OptunaSearchParams, _C),
    DsTool("blend_models", classification.blend_models, s.BlendModelsParams, _C),
    DsTool("stack_models", classification.stack_models, s.StackModelsParams, _C),
    DsTool(
        "blend_iteration_models",
        classification.blend_iteration_models,
        s.BlendIterationModelsParams,
        _C,
    ),
    DsTool(
        "hill_climb_ensemble", classification.hill_climb_ensemble, s.HillClimbEnsembleParams, _C
    ),
    DsTool("logit_stack", classification.logit_stack, s.LogitStackParams, _C),
    DsTool(
        "rank_average_ensembles",
        classification.rank_average_ensembles,
        s.RankAverageEnsemblesParams,
        _I,
    ),
    DsTool("diversity_report", classification.diversity_report, s.DiversityReportParams, _I),
    DsTool(
        "archive_iteration_best_model",
        archive.archive_iteration_best_model,
        s.ArchiveIterationBestModelParams,
        _E,
    ),
    DsTool("train_final_model", classification.train_final_model, s.TrainFinalModelParams, _C),
    DsTool("optimize_threshold", classification.optimize_threshold, s.OptimizeThresholdParams, _T),
    DsTool("cross_val", evaluation.cross_val, s.CrossValParams, _C),
    DsTool("calc_metrics", evaluation.calc_metrics, s.CalcMetricsParams, _I),
    DsTool("eval_report", evaluation.eval_report, s.EvalReportParams, _I),
    DsTool("generate_submission", evaluation.generate_submission, s.GenerateSubmissionParams, _I),
    DsTool("feature_importance", evaluation.feature_importance, s.FeatureImportanceParams, _I),
    DsTool(
        "drop_low_importance_features",
        evaluation.drop_low_importance_features,
        s.DropLowImportanceFeaturesParams,
        _I,
    ),
    DsTool("fit_prophet", forecasting.fit_prophet, s.FitProphetParams, _C),
    DsTool("fit_arima", forecasting.fit_arima, s.FitArimaParams, _C),
    DsTool("fit_xgboost_ts", forecasting.fit_xgboost_ts, s.FitXgboostTsParams, _C),
    DsTool("cross_val_ts", forecasting.cross_val_ts, s.CrossValTsParams, _C),
    DsTool(
        "calc_forecast_metrics", forecasting.calc_forecast_metrics, s.CalcForecastMetricsParams, _I
    ),
)

TOOLS_BY_NAME: dict[str, DsTool] = {tool.name: tool for tool in TOOLS}
TOOLS_BY_PARAMS: dict[type[s.ToolParams], DsTool] = {tool.params: tool for tool in TOOLS}
if len(TOOLS_BY_PARAMS) != len(TOOLS):  # pragma: no cover - a registry bug
    raise RuntimeError("two tools share a parameter model; the child job dispatch needs one each")
