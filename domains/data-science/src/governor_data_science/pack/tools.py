"""The ds-tools target and its tool names, as the pack uses them.

ds-tools (plan 1.2) serves every tool here, one container per run.
:data:`DS_TOOLS_CATALOG` is the pack's own copy of its listing, so the pack
never imports ds-tools: the 73 tools of GOVERNOR's ``_TOOL_TABLE`` (less
``restore_unresampled_split`` and ``archive_iteration_best_model``, which only
the engine calls), the job-status tool, the engine-only endpoints the engine
policy calls, and the MCP kit's control-plane tools the core calls.
``domains/ds-tools/tests/contract/test_manifest.py`` compares the server's
listing with this catalog.
"""

from __future__ import annotations

from typing import Final

from governor_core.engine.profile import EngineProfile, control_plane_tools
from governor_core.policy.catalog import CatalogTool, ToolCatalog
from governor_core.policy.names import QualifiedTool

__all__ = [
    "AGENT_TOOLS",
    "CONTROL_PLANE_TOOLS",
    "DS_TOOLS_CATALOG",
    "ENGINE_ONLY_TOOLS",
    "RISKY_TOOLS",
    "TARGET",
    "Tool",
    "bare_name",
    "qualify",
]

TARGET: Final = "ds-tools"
"""The MCP target that serves the run's ds-tools container."""


def qualify(tool: str) -> QualifiedTool:
    """``ds-tools/<tool>``."""
    return QualifiedTool(target=TARGET, tool=tool)


def bare_name(name: str) -> str:
    """The tool part of ``ds-tools/<tool>``; other names are returned as is."""
    target, sep, tool = name.partition("/")
    return tool if sep and target == TARGET else name


class Tool:
    """The ds-tools names the engine policy and gates refer to."""

    # Inspection and seeding (engine-only, plan 1.2 and 1.9).
    INSPECT_DATASET: Final = qualify("inspect_dataset")
    CHECK_METRIC: Final = qualify("check_metric")
    GET_CAPABILITIES: Final = qualify("get_capabilities")
    SEED_RUN_CONFIG: Final = qualify("seed_run_config")
    # Ledger reads (engine-only).
    GET_CONFIG: Final = qualify("get_config")
    GET_LEDGER_VALUE: Final = qualify("get_ledger_value")
    # Between-phase actions (engine-only).
    SET_MODELING_ITERATION: Final = qualify("set_modeling_iteration")
    ARCHIVE_ITERATION_BEST_MODEL: Final = qualify("archive_iteration_best_model")
    PERSIST_OOFS: Final = qualify("persist_oofs")
    RESTORE_UNRESAMPLED_SPLIT: Final = qualify("restore_unresampled_split")
    # Tools agents also hold.
    LIST_DATASETS: Final = qualify("list_datasets")
    BLEND_ITERATION_MODELS: Final = qualify("blend_iteration_models")
    CALC_METRICS: Final = qualify("calc_metrics")
    CALC_FORECAST_METRICS: Final = qualify("calc_forecast_metrics")
    STACK_MODELS: Final = qualify("stack_models")
    RESAMPLE: Final = qualify("resample")
    GET_JOB_STATUS: Final = qualify("get_job_status")
    GET_STATS: Final = qualify("get_stats")
    DROP_COLUMNS: Final = qualify("drop_columns")
    # Risky (plan 6.7).
    CREATE_FORMULA_COLUMN: Final = qualify("create_formula_column")
    GENERATE_SUBMISSION: Final = qualify("generate_submission")


ENGINE_ONLY_TOOLS: Final[frozenset[QualifiedTool]] = frozenset(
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
    }
)

CONTROL_PLANE_TOOLS: Final[frozenset[QualifiedTool]] = control_plane_tools(
    EngineProfile(
        tool_catalog=ToolCatalog(tools=()), tool_servers=(TARGET,), checkpoint_target=TARGET
    )
)
"""The MCP kit's engine-only tools that the core calls (``open_visit``,
``cancel_jobs`` and the checkpoint tools): ds-tools serves them as the run's
only tool server and checkpoint target. Taken from the core, so the catalog
follows the kit."""

_AGENT_TOOL_NAMES = (
    # EDA
    "list_datasets",
    "get_stats",
    "plot_corr",
    "detect_sentinels",
    "diagnose_train_test_split",
    # Cleaning
    "impute_nulls",
    "impute_knn",
    "replace_values",
    "winsorize_columns",
    "add_percentile_indicator",
    "drop_columns",
    "binarize_target",
    "cast_dtype",
    "concat_train_test",
    "augment_with_external",
    "split_off_unlabelled",
    "re_concat",
    # Feature engineering
    "one_hot_encode",
    "create_interaction_term",
    "create_formula_column",
    "add_polynomial_features",
    "add_binned_feature",
    "add_missing_indicator",
    "scale_features",
    "label_encode",
    "target_encode",
    "frequency_encode",
    "extract_date_features",
    "add_lag_features",
    "add_trend_features",
    "log_transform",
    "merge_datasets",
    "aggregate_dataset",
    "add_group_stats",
    "resample",
    "build_augmented_split",
    # Modeling and tuning
    "fit_xgboost",
    "fit_lightgbm",
    "fit_catboost",
    "fit_random_forest",
    "fit_seed_ensemble",
    "fit_decision_tree",
    "fit_histgb",
    "fit_knn",
    "fit_logistic_regression",
    "fit_mlp",
    "fit_realmlp",
    "fit_tabm",
    "fit_linear_regression",
    "grid_search",
    "optuna_search",
    "blend_models",
    "stack_models",
    "blend_iteration_models",
    "hill_climb_ensemble",
    "logit_stack",
    "rank_average_ensembles",
    "diversity_report",
    "train_final_model",
    "optimize_threshold",
    # Evaluation
    "cross_val",
    "calc_metrics",
    "eval_report",
    "generate_submission",
    "feature_importance",
    "drop_low_importance_features",
    # Forecasting
    "fit_prophet",
    "fit_arima",
    "fit_xgboost_ts",
    "cross_val_ts",
    "calc_forecast_metrics",
    # Jobs
    "get_job_status",
)

AGENT_TOOLS: Final[frozenset[QualifiedTool]] = frozenset(qualify(n) for n in _AGENT_TOOL_NAMES)
"""Tools an agent role may hold."""

RISKY_TOOLS: Final[frozenset[QualifiedTool]] = frozenset(
    {
        # Evaluates a model-written expression inside the tool server: the
        # one code-evaluation surface ds-tools has, guarded only by the
        # tool's own token scan.
        Tool.CREATE_FORMULA_COLUMN,
        # Writes the run's deliverable, under a file name the model picks.
        Tool.GENERATE_SUBMISSION,
    }
)
"""Tools whose every call gets G4's decision-model check (plan 6.7): the
ones that run model-written code or write the run's output. The role policy
still decides who may call them."""

DS_TOOLS_CATALOG: Final = ToolCatalog(
    tools=(
        *(CatalogTool(name=t) for t in sorted(AGENT_TOOLS, key=str)),
        *(
            CatalogTool(name=t, engine_only=True)
            for t in sorted(ENGINE_ONLY_TOOLS | CONTROL_PLANE_TOOLS, key=str)
        ),
    )
).marked_risky(RISKY_TOOLS)
