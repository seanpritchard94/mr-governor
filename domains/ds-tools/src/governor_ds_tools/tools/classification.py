"""Modeling tool implementations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor  # type: ignore[attr-defined]  # xgboost does not re-export its estimators

from governor_ds_tools.results import (
    BEST_MODEL_STALE,
    CV_ON_RESAMPLED,
    RESAMPLED_SPLIT,
    RESERVED_SPLIT,
    ToolResult,
)
from governor_ds_tools.schemas import (
    BlendIterationModelsParams,
    BlendModelsParams,
    DiversityReportParams,
    FitCatboostParams,
    FitDecisionTreeParams,
    FitHistGBParams,
    FitKNNParams,
    FitLightgbmParams,
    FitLinearRegressionParams,
    FitLogisticRegressionParams,
    FitMLPParams,
    FitRandomForestParams,
    FitRealMLPParams,
    FitSeedEnsembleParams,
    FitTabMParams,
    FitXgboostParams,
    GridSearchParams,
    HillClimbEnsembleParams,
    LogitStackParams,
    OptimizeThresholdParams,
    OptunaSearchParams,
    RankAverageEnsemblesParams,
    StackModelsParams,
    TrainFinalModelParams,
)
from governor_ds_tools.tools._helpers import (
    _auto_encode_target,
    _clean_xgb_params,
    _get_target_metric,
    _is_classification,
    _safe_params,
    categorical_column_names,
    encode_categoricals_as_codes,
    extract_fit_params,
    format_split_note,
    hoist_early_stopping_rounds,
    load_or_split_train_test,
    maybe_update_best_model,
    ordered_row_id_hash,
    record_fit_as_best_if_better,
    reject_reserved_split_dataset,
)
from governor_ds_tools.tools.focal_loss import (
    LightGBMFocalClassifier,
    make_focal_objective,
    resolve_alpha,
)

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger

logger = logging.getLogger(__name__)


def _noop_progress(_msg: str) -> None:
    pass


def _maybe_set_catboost_cat_features(
    params_dict: dict[str, Any],
    model_type: str,
    cat_feature_names: list[str],
) -> None:
    """Idempotently inject ``cat_features`` into a CatBoost params dict.

    No-op when model_type isn't catboost, the names list is empty, or
    the caller already supplied ``cat_features`` (explicit override
    wins). Without this CatBoost treats category-dtype columns as
    numeric and loses its ordered target-statistics encoding.
    """
    if model_type == "catboost" and cat_feature_names and "cat_features" not in params_dict:
        params_dict["cat_features"] = list(cat_feature_names)


def _set_catboost_feature_names(model: Any, feature_cols: list[str]) -> None:
    """Stamp ``feature_names_in_`` on a fitted CatBoost model.

    CatBoost doesn't auto-populate this attribute the way sklearn
    estimators do, but downstream schema checks and column-alignment
    helpers read it off any fit model. Mirrors what fit_catboost does
    so seed-ensemble bases stay consistent.
    """
    model.feature_names_in_ = np.array(feature_cols)


def _clone_without_early_stopping(base: Any) -> Any:
    """Clone an estimator and strip early-stopping params that need an eval_set.

    Uses ``sklearn.base.clone`` as the primary path, direct
    reconstruction via ``type(base)(**base.get_params())`` fails on any
    ``Pipeline`` (its ``get_params(deep=True)`` returns per-step entries
    like ``{'scaler': <obj>, 'regressor__alpha': 1.0}`` that aren't valid
    kwargs to ``Pipeline.__init__(steps)``). Seen in the 2026-04-21 CLTV
    run.

    Falls back to ``type(base)(**base.get_params(deep=False))`` when
    sklearn's clone refuses with ``"Cannot clone object …"``. That
    refusal fires when an estimator's ``__init__`` makes a defensive
    copy of a mutable param value (e.g. CatBoost copies a list-valued
    ``cat_features``), failing sklearn's post-roundtrip identity check
    even though equality holds. Verified: CatBoost's ``__init__`` accepts
    its own ``get_params(deep=False)`` round-trip cleanly. The
    deep=False guard means the fallback can't accidentally feed a
    Pipeline's flattened deep-param dict into ``Pipeline.__init__``:
    those land in the sklearn-clone path above.

    Used by both ``train_final_model``'s 100%-data retrain and
    ``stack_models``' OOF/refit loops, where the caller intends to fit
    on data with no held-out validation split.
    """
    from sklearn.base import clone

    try:
        cloned = clone(base)
    except RuntimeError as exc:
        # Tolerate the CatBoost-style identity-check failure. Any other
        # RuntimeError means something genuinely wrong with the estimator
        # , re-raise so the caller sees it.
        if "Cannot clone object" not in str(exc):
            raise
        cloned = type(base)(**base.get_params(deep=False))
    # Three early-stopping conventions across the libraries this tool
    # is asked to clone:
    #   - xgboost / lightgbm / catboost: ``early_stopping_rounds`` + ``callbacks``
    #   - sklearn MLPClassifier: ``early_stopping=True`` (boolean) + reserves
    #     ``validation_fraction`` of training data internally
    # Both need to be stripped, otherwise each OOF clone re-reserves a
    # nested 10% val split on top of the CV fold split, training on
    # 81% instead of 90% of fold data. set_params raises on unknown
    # keys so we only strip what's actually exposed.
    nested_keys = (
        "early_stopping_rounds",
        "callbacks",
        "early_stopping",
        "classifier__early_stopping",
        "classifier__early_stopping_rounds",
        "classifier__callbacks",
    )
    available = set(cloned.get_params(deep=True).keys())
    overrides: dict[str, Any] = {}
    for key in nested_keys:
        if key not in available:
            continue
        # ``early_stopping`` on sklearn MLPClassifier is a boolean:
        # set False, not None. Everything else accepts None.
        overrides[key] = False if key.endswith("early_stopping") else None
    if overrides:
        cloned.set_params(**overrides)
    return cloned


def _new_score_beats_prior(
    current_score: float,
    prior_best: float,
    metric_name: str,
) -> bool:
    """True when ``current_score`` strictly beats ``prior_best`` for ``metric_name``.

    Respects the metric's direction: lower-is-better for rmse / mae /
    logloss / etc.; higher-is-better otherwise. Mirrors the direction
    convention used in ``_helpers.maybe_update_best_model``.
    """
    from governor_ds_tools.tools._helpers import _metric_is_lower_better

    if _metric_is_lower_better(metric_name):
        return current_score < prior_best
    return current_score > prior_best


def _format_best_model_note(
    is_new_best: bool,
    prior_best: float | None,
    metric_name: str,
    prior_metric: str | None = None,
    current_score: float | None = None,
) -> str:
    """Human-readable tail appended to fit_* / optuna / stack result messages.

    New best → announce it so agents notice and stop discarding progress by
    re-training on worse params. Regression → point at ``best_model`` so the
    agent can recover without guessing which prior fit was strongest.

    When ``prior_metric`` differs from ``metric_name`` the current tool is
    reporting an incomparable metric (e.g. ``stack_models`` emitting r2
    while the workflow tracks rmse). The note names the tracked metric
    explicitly so the agent doesn't assume the current score can be
    compared against the tracked best.

    Stale-replace case: ``maybe_update_best_model`` promotes a fresh fit
    over a stale prior best (one whose feature schema doesn't match the
    current dataset) even when the fresh score is lower, the stale
    prior literally can't predict on current data. When that happens
    the previous "beats previous X" message was misleading (it implied
    a genuine improvement). With ``current_score`` supplied we can
    detect the case and render an accurate stale-replace message
    instead. Older callers that don't pass ``current_score`` fall back
    to the original phrasing.
    """
    if is_new_best:
        if prior_best is None:
            return f" First tracked {metric_name}, saved as 'best_model'."
        if current_score is not None and not _new_score_beats_prior(
            current_score,
            prior_best,
            metric_name,
        ):
            # Stale-replace: prior was higher (lower for lower-better
            # metrics) but on an incompatible feature schema. Promote
            # the current fit since the prior can't predict on this
            # dataset, but say so clearly, the agent should not read
            # this as a "we improved" signal.
            return (
                f" Replaced stale best_model ({metric_name}={prior_best:.4f} "
                f"on a prior-schema fit that can't predict on current "
                f"features) with this fit ({metric_name}={current_score:.4f}). "
                f"Score is NOT an improvement, the swap is a recovery "
                f"from feature-set drift, not progress on the model. "
                f"Saved as 'best_model'."
            )
        if current_score is not None:
            return (
                f" New best {metric_name}={current_score:.4f}: beats previous "
                f"{prior_best:.4f}. Saved as 'best_model'."
            )
        return f" New best {metric_name}: beats previous {prior_best:.4f}. Saved as 'best_model'."
    # Not a new best, the prior 'best_model' in the ledger is better than
    # what we just fit. Make this loud so the agent uses best_model for
    # downstream evaluation / final training instead of silently overwriting.
    prior_str = f"{prior_best:.4f}" if prior_best is not None else "(unset)"
    tracked_metric = prior_metric or metric_name
    if prior_metric and prior_metric != metric_name:
        return (
            f" NOTE: 'best_model' is tracked in {tracked_metric}="
            f"{prior_str}; the current fit reports {metric_name}="
            f"which isn't comparable, so 'best_model' was not replaced. "
            f"Report the configured target metric if you need this fit "
            f"to compete for best_model."
        )
    return (
        f" NOTE: 'best_model' still holds a better fit "
        f"({tracked_metric}={prior_str}). Reference 'best_model' for "
        f"evaluation/final training rather than 'model'."
    )


async def fit_xgboost(
    ledger: Ledger,
    params: FitXgboostParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Split data, fit an XGBoost model, store model + train/test refs."""
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_xgboost")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_xgboost",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    has_cat = split.has_cat
    label_encoder = split.encoder

    cls = _is_classification(y_train)

    # Pull early_stopping_rounds out of the nested params dict if the caller
    # packed it there instead of using the top-level field, otherwise the
    # model gets the constructor arg but we never build eval_set, and
    # model.fit blows up with "early stopping requires a validation dataset".
    user_params, early_stopping_rounds = hoist_early_stopping_rounds(
        params.params,
        params.early_stopping_rounds,
    )
    model_params: dict[str, Any] = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        **({"enable_categorical": True, "tree_method": "hist"} if has_cat else {}),
        **_clean_xgb_params(user_params),
    }
    if cls:
        # Use mlogloss for multi-class, logloss for binary
        n_classes = int(pd.concat([y_train, y_test]).nunique())
        default_metric = "mlogloss" if n_classes > 2 else "logloss"
        model_params.setdefault("eval_metric", default_metric)

    # Focal loss wiring: classification only. Replaces the library's
    # built-in softmax objective with an (1-p_y)^gamma weighted variant
    # that concentrates gradient on the examples the model currently
    # gets wrong, strictly better than class_weight='balanced' alone
    # on severely imbalanced problems in most published benchmarks.
    focal_note = ""
    if params.focal_loss:
        if not cls:
            return ToolResult(
                message=(
                    "focal_loss=True is only supported for classification; "
                    "the target column looks like regression."
                )
            )
        alpha = resolve_alpha(
            params.focal_alpha,
            np.asarray(y_train),
            n_classes,
        )
        model_params["objective"] = make_focal_objective(
            params.focal_gamma,
            alpha,
        )
        if n_classes > 2:
            model_params["num_class"] = n_classes
        focal_note = (
            f", focal_loss(gamma={params.focal_gamma}, "
            f"alpha={[round(a, 3) for a in alpha.tolist()]})"
        )

    kind = "classification" if cls else "regression"
    progress(
        f"fitting XGBoost ({kind}) on {len(x_train):,} rows x {x_train.shape[1]} features, "
        f"n_estimators={model_params['n_estimators']}"
    )
    model = (XGBClassifier if cls else XGBRegressor)(**model_params)

    fit_kwargs: dict[str, Any] = {}
    if early_stopping_rounds is not None:
        fit_kwargs["eval_set"] = [(x_test, y_test)]
        fit_kwargs["verbose"] = False
        model_params["early_stopping_rounds"] = early_stopping_rounds
        model.set_params(early_stopping_rounds=early_stopping_rounds)

    model.fit(x_train, y_train, **fit_kwargs)
    progress("XGBoost fit complete, evaluating")

    # Store artefacts under both generic and named keys
    await ledger.put("model", model)
    await ledger.put("model_xgboost", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_xgboost",
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    es_note = f", early_stopping={early_stopping_rounds}" if early_stopping_rounds else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained XGBoost ({kind}){encoded_note}{es_note}{focal_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_xgboost'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_lightgbm(
    ledger: Ledger,
    params: FitLightgbmParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a LightGBM model."""
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_lightgbm")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_lightgbm",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)

    # See fit_xgboost for why we hoist early_stopping_rounds here.
    user_params, early_stopping_rounds = hoist_early_stopping_rounds(
        params.params,
        params.early_stopping_rounds,
    )
    model_params: dict[str, Any] = {
        "n_estimators": 100,
        "max_depth": -1,
        "learning_rate": 0.1,
        "random_state": 42,
        "verbose": -1,
        **user_params,
    }
    # GOSS boosting does not support bagging (subsample)
    if model_params.get("boosting_type") == "goss":
        model_params.pop("subsample", None)
        model_params.pop("bagging_fraction", None)
        model_params.pop("bagging_freq", None)

    # Focal loss wiring, see fit_xgboost for the full rationale.
    focal_note = ""
    if params.focal_loss:
        if not cls:
            return ToolResult(
                message=(
                    "focal_loss=True is only supported for classification; "
                    "the target column looks like regression."
                )
            )
        n_classes = int(pd.concat([y_train, y_test]).nunique())
        alpha = resolve_alpha(
            params.focal_alpha,
            np.asarray(y_train),
            n_classes,
        )
        model_params["objective"] = make_focal_objective(
            params.focal_gamma,
            alpha,
        )
        if n_classes > 2:
            model_params["num_class"] = n_classes
        focal_note = (
            f", focal_loss(gamma={params.focal_gamma}, "
            f"alpha={[round(a, 3) for a in alpha.tolist()]})"
        )

    kind = "classification" if cls else "regression"
    progress(
        f"fitting LightGBM ({kind}) on {len(x_train):,} rows x {x_train.shape[1]} features, "
        f"n_estimators={model_params['n_estimators']}"
    )
    model = (LGBMClassifier if cls else LGBMRegressor)(**model_params)

    fit_kwargs: dict[str, Any] = {}
    if early_stopping_rounds is not None:
        import lightgbm as lgb

        fit_kwargs["eval_set"] = [(x_test, y_test)]
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(early_stopping_rounds),
            lgb.log_evaluation(-1),
        ]

    model.fit(x_train, y_train, **fit_kwargs)
    progress("LightGBM fit complete, evaluating")

    # LightGBM's sklearn wrapper emits raw scores (not labels/probabilities)
    # from predict/predict_proba when a custom objective is installed, see
    # LightGBMFocalClassifier for the full story. Wrap before storing so
    # every downstream tool sees the conventional interface.
    final_model: Any = model
    if params.focal_loss and cls:
        classes = np.sort(pd.concat([y_train, y_test]).unique())
        final_model = LightGBMFocalClassifier(model, classes)

    await ledger.put("model", final_model)
    await ledger.put("model_lightgbm", final_model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=final_model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_lightgbm",
        fit_params=extract_fit_params(final_model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    es_note = f", early_stopping={early_stopping_rounds}" if early_stopping_rounds else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained LightGBM ({kind}){encoded_note}{es_note}{focal_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_lightgbm'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_catboost(
    ledger: Ledger,
    params: FitCatboostParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a CatBoost model."""
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_catboost")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_catboost",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder
    feature_cols = list(x_train.columns)

    cls = _is_classification(y_train)

    # See fit_xgboost for why we hoist early_stopping_rounds here.
    user_params, early_stopping_rounds = hoist_early_stopping_rounds(
        params.params,
        params.early_stopping_rounds,
    )
    # CatBoost rejects having both random_seed and random_state, normalize
    if "random_state" in user_params:
        user_params.pop("random_seed", None)
        defaults = {"iterations": 100, "depth": 6, "learning_rate": 0.1, "verbose": 0}
    else:
        defaults = {
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.1,
            "random_seed": 42,
            "verbose": 0,
        }
    model_params: dict[str, Any] = {**defaults, **user_params}
    # CatBoost's default bootstrap (Bayesian) doesn't support subsample
    if "subsample" in model_params and "bootstrap_type" not in model_params:
        model_params["bootstrap_type"] = "Bernoulli"
    # bagging_temperature is only valid with Bayesian bootstrap
    if "bagging_temperature" in model_params and model_params.get("bootstrap_type") != "Bayesian":
        model_params.pop("bagging_temperature")
    # Clamp depth to 12 to prevent runaway training times
    if model_params.get("depth", 6) > 12:
        model_params["depth"] = 12
    if early_stopping_rounds is not None:
        model_params["early_stopping_rounds"] = early_stopping_rounds
    _maybe_set_catboost_cat_features(
        model_params,
        "catboost",
        categorical_column_names(x_train),
    )

    kind = "classification" if cls else "regression"
    progress(
        f"fitting CatBoost ({kind}) on {len(x_train):,} rows x {x_train.shape[1]} features, "
        f"iterations={model_params['iterations']}"
    )
    model = (CatBoostClassifier if cls else CatBoostRegressor)(**model_params)

    fit_kwargs: dict[str, Any] = {}
    if early_stopping_rounds is not None:
        fit_kwargs["eval_set"] = (x_test, y_test)

    model.fit(x_train, y_train, **fit_kwargs)
    _set_catboost_feature_names(model, feature_cols)
    progress("CatBoost fit complete, evaluating")

    await ledger.put("model", model)
    await ledger.put("model_catboost", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=feature_cols,
        target_col=params.target_col,
        fit_tool="fit_catboost",
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    es_note = f", early_stopping={early_stopping_rounds}" if early_stopping_rounds else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained CatBoost ({kind}){encoded_note}{es_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_catboost'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


# ---------------------------------------------------------------------------
# Small-data-friendly scikit-learn models
# ---------------------------------------------------------------------------
#
# RandomForest, DecisionTree, and LogisticRegression exist alongside the
# gradient boosters because "default playbook" on small or medium tabular
# data is bagging / linear / single-tree, not gradient boosting. A
# dermatology dataset with 366 rows saturates at 0.99 with a
# GridSearchCV-tuned RandomForest; the same data saturates at ~0.96 with
# aggressively-tuned CatBoost because boosting overfits tiny data. These
# three tools give the Modeling specialist the choice rather than locking
# it into the booster-only regime.


async def fit_random_forest(
    ledger: Ledger,
    params: FitRandomForestParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a sklearn RandomForest on the reuseable split."""
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_random_forest")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_random_forest",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    model_params: dict[str, Any] = {
        "n_estimators": 100,
        "random_state": 42,
        "n_jobs": -1,
        **(params.params or {}),
    }

    kind = "classification" if cls else "regression"
    progress(
        f"fitting RandomForest ({kind}) on {len(x_train):,} rows x {x_train.shape[1]} features, "
        f"n_estimators={model_params['n_estimators']}"
    )
    model = (RandomForestClassifier if cls else RandomForestRegressor)(**model_params)
    model.fit(x_train, y_train)
    progress("RandomForest fit complete, evaluating")

    await ledger.put("model", model)
    await ledger.put("model_random_forest", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_random_forest",
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained RandomForest ({kind}){encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_random_forest'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_histgb(
    ledger: Ledger,
    params: FitHistGBParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a sklearn HistGradientBoosting model."""
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_histgb")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_histgb",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    user_params, early_stopping_rounds = hoist_early_stopping_rounds(
        params.params,
        params.early_stopping_rounds,
    )
    model_params: dict[str, Any] = {
        "max_iter": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        **user_params,
    }
    if early_stopping_rounds is not None:
        model_params["early_stopping"] = True
        model_params["n_iter_no_change"] = early_stopping_rounds
        model_params["validation_fraction"] = 0.1

    kind = "classification" if cls else "regression"
    progress(
        f"fitting HistGradientBoosting ({kind}) on {len(x_train):,} rows x "
        f"{x_train.shape[1]} features, max_iter={model_params['max_iter']}"
    )
    model = (HistGradientBoostingClassifier if cls else HistGradientBoostingRegressor)(
        **model_params,
    )
    model.fit(x_train, y_train)
    progress("HistGradientBoosting fit complete, evaluating")

    await ledger.put("model", model)
    await ledger.put("model_histgb", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_histgb",
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    es_note = f", early_stopping={early_stopping_rounds}" if early_stopping_rounds else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained HistGradientBoosting ({kind}){encoded_note}{es_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_histgb'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_knn(
    ledger: Ledger,
    params: FitKNNParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a StandardScaler + KNeighborsClassifier/Regressor pipeline."""
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_knn")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_knn",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    user_params: dict[str, Any] = {
        "n_neighbors": params.n_neighbors,
        "n_jobs": -1,
        **(params.params or {}),
    }

    kind = "classification" if cls else "regression"
    step_name = "classifier" if cls else "regressor"
    estimator_cls = KNeighborsClassifier if cls else KNeighborsRegressor
    progress(
        f"fitting KNN ({kind}, k={user_params['n_neighbors']}) on "
        f"{len(x_train):,} rows x {x_train.shape[1]} features"
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (step_name, estimator_cls(**user_params)),
        ]
    )
    model.fit(x_train, y_train)
    progress("KNN fit complete, evaluating")

    model_key = params.model_key
    await ledger.put("model", model)
    await ledger.put(model_key, model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    # Derive the OOF fit_tool name from the model_key so each variant
    # gets its own OOF slot (e.g. model_knn_k3 → fit_knn_k3).
    oof_tool = model_key.replace("model_", "fit_", 1)
    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool=oof_tool,
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained KNN ({kind}, k={user_params['n_neighbors']})"
            f"{encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and '{model_key}'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_decision_tree(
    ledger: Ledger,
    params: FitDecisionTreeParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a single sklearn DecisionTree, interpretable baseline."""
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_decision_tree")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_decision_tree",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    model_params: dict[str, Any] = {
        "random_state": 42,
        **(params.params or {}),
    }

    kind = "classification" if cls else "regression"
    progress(
        f"fitting DecisionTree ({kind}) on {len(x_train):,} rows x {x_train.shape[1]} features"
    )
    model = (DecisionTreeClassifier if cls else DecisionTreeRegressor)(**model_params)
    model.fit(x_train, y_train)
    progress("DecisionTree fit complete, evaluating")

    await ledger.put("model", model)
    await ledger.put("model_decision_tree", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_decision_tree",
        fit_params=extract_fit_params(model),
    )
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained DecisionTree ({kind}){encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_decision_tree'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def _fit_scaled_pipeline(
    ledger: Ledger,
    params: Any,
    *,
    caller: str,
    model_key: str,
    display_name: str,
    kind: Literal["classification", "regression"],
    estimator_builder: Callable[[], Any],
    wrong_target_msg: str,
    progress_detail: str = "",
    kind_detail: str = "",
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Shared body for fit_logistic_regression / fit_mlp / fit_linear_regression.

    These tools all wrap a sklearn estimator in a StandardScaler Pipeline
    so each CV fold's scaler is fit on that fold's training data only:
    no leakage of validation statistics. Categoricals are integer-encoded
    upstream because sklearn estimators reject ``category`` dtype.

    ``estimator_builder`` returns the unscaled inner estimator (it's a
    callable rather than a pre-built instance so the caller's pipeline
    construction stays one-line at the call site). ``kind`` drives the
    target-type guard, the pipeline step name (``classifier``/``regressor``),
    and the parenthesized note in the result message.
    """
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, caller)
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller=caller,
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    is_classification_kind = kind == "classification"
    if cls != is_classification_kind:
        return ToolResult(message=wrong_target_msg)

    step_name = "classifier" if is_classification_kind else "regressor"
    kind_label = f"{kind}, {kind_detail}" if kind_detail else kind
    progress(
        f"fitting {display_name} ({kind_label}) on {len(x_train):,} rows x "
        f"{x_train.shape[1]} features{progress_detail}"
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (step_name, estimator_builder()),
        ]
    )
    model.fit(x_train, y_train)
    progress(f"{display_name} fit complete, evaluating")

    await ledger.put("model", model)
    await ledger.put(model_key, model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool=caller,
        fit_params=extract_fit_params(model),
    )

    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained {display_name} ({kind_label}){encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and '{model_key}'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_logistic_regression(
    ledger: Ledger,
    params: FitLogisticRegressionParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a StandardScaler + LogisticRegression pipeline.

    Linear models are scale-sensitive, so the tool composes a scaler and
    the classifier into a sklearn Pipeline automatically, the caller
    can treat it like any other fit_* tool. Regression targets are
    rejected with a clear error (this tool is classifier-only).
    """
    model_params: dict[str, Any] = {
        "random_state": 42,
        "max_iter": 1000,
        **(params.params or {}),
    }
    return await _fit_scaled_pipeline(
        ledger,
        params,
        caller="fit_logistic_regression",
        model_key="model_logistic_regression",
        display_name="LogisticRegression",
        kind="classification",
        estimator_builder=lambda: LogisticRegression(**model_params),
        wrong_target_msg=(
            "fit_logistic_regression is classification-only; the target "
            "column looks like regression. Use fit_random_forest or "
            "fit_xgboost for regression targets."
        ),
        progress_cb=progress_cb,
    )


def _run_realmlp_worker(
    *,
    payload: dict[str, Any],
    mode: str,
    label: str,
    progress: Callable[[str], None],
) -> Any:
    """Run a pytabkit (RealMLP-TD or TabM) fit or predict, in process.

    GOVERNOR ran this in a fresh subprocess, with torch pinned to one
    thread, because the in-process path crashed or hung on macOS (LLVM
    ``libomp``). ds-tools runs only in a Linux container, where spike S5
    found no crash or hang (decision record 0005), so the subprocess and
    the thread pin are gone. Long fits already run in the MCP kit's
    spawned child job, which the kit can kill, so a crash would fail one
    job, not the server. The payloads keep GOVERNOR's shape:

    - ``mode="fit"``: ``x_train``, ``y_train``, ``realmlp_params`` and
      ``estimator`` (``"realmlp"``, the default, or ``"tabm"``); returns
      the fitted estimator;
    - ``mode="predict"``: ``model``, ``x`` and ``kind`` (``"proba"`` or
      ``"label"``); returns a numpy array.

    ``label`` names the operation in error messages.
    """
    try:
        if mode == "predict":
            model = payload["model"]
            x = payload["x"]
            kind = payload.get("kind", "proba")
            progress(f"predicting ({kind}) on {len(x):,} rows")
            result = model.predict(x) if kind == "label" else model.predict_proba(x)
            return np.asarray(result)
        x_train = payload["x_train"]
        y_train = payload["y_train"]
        realmlp_params: dict[str, Any] = payload.get("realmlp_params") or {}
        estimator = payload.get("estimator", "realmlp")
        progress("importing pytabkit")
        if estimator == "tabm":
            from pytabkit import TabM_D_Classifier as estimator_cls

            estimator_label = "TabM"
        else:
            from pytabkit import RealMLP_TD_Classifier as estimator_cls

            estimator_label = "RealMLP-TD"
        n_rows, n_cols = x_train.shape
        n_cv = realmlp_params.get("n_cv", 1)
        progress(f"fitting {estimator_label} on {n_rows:,} rows × {n_cols} features, n_cv={n_cv}")
        model = estimator_cls(**realmlp_params)
        model.fit(x_train, y_train)
        return model
    except Exception as exc:
        raise RuntimeError(f"{label} failed: {type(exc).__name__}: {exc}") from exc


async def _fit_realmlp_in_subprocess(
    *,
    x_train: Any,
    y_train: Any,
    realmlp_params: dict[str, Any],
    progress: Callable[[str], None],
    estimator: str = "realmlp",
    label: str = "fit_realmlp",
) -> Any:
    """Fit a pytabkit estimator; return it fitted.

    ``estimator`` selects RealMLP-TD (default) or TabM. Thin wrapper over
    :func:`_run_realmlp_worker`. The name is GOVERNOR's, which fitted in
    a subprocess; ds-tools fits in process, inside the kit's child job
    (decision record 0005).
    """
    return _run_realmlp_worker(
        payload={
            "x_train": x_train,
            "y_train": y_train,
            "realmlp_params": realmlp_params,
            "estimator": estimator,
        },
        mode="fit",
        label=label,
        progress=progress,
    )


def _predict_realmlp_in_subprocess(
    *,
    model: Any,
    x: Any,
    kind: str,
    progress: Callable[[str], None],
) -> np.ndarray:
    """Run a fitted RealMLP's inference.

    ``kind`` is ``"proba"`` (``predict_proba``) or ``"label"``
    (``predict``). GOVERNOR ran it in a subprocess because RealMLP's
    predict builds a Lightning Trainer that hung libomp in its macOS MCP
    process; ds-tools runs on Linux, where spike S5 found no hang, and
    every tool that predicts with it runs in the kit's child job
    (decision record 0005).
    """
    return _run_realmlp_worker(  # type: ignore[no-any-return]  # the worker returns the estimator's untyped predictions
        payload={"model": model, "x": x, "kind": kind},
        mode="predict",
        label="fit_realmlp predict",
        progress=progress,
    )


class _RealMLPSubprocessModel:
    """Picklable sklearn-style estimator that runs **both** fit and
    inference of a pytabkit model (RealMLP-TD or TabM) through
    :func:`_run_realmlp_worker`. The name is GOVERNOR's, where that was a
    subprocess; in ds-tools it runs in process, in the kit's child job
    (decision record 0005). GOVERNOR's rationale follows.

    A fitted pytabkit classifier is safe to *unpickle* in the
    parent (it just rebuilds tensors), but calling its ``fit`` or
    ``predict``/``predict_proba`` there constructs a Lightning Trainer
    that spins up libomp and deadlocks/SIGSEGVs the parent MCP process.
    We store this wrapper as the model so that **every** downstream
    consumer, fit-time scoring, ``calc_metrics``, blending, final
    submission, and the clone-then-refit paths in ``train_final_model``
    and ``stack_models``, transparently gets subprocess isolation
    without each call site needing to know pytabkit models are special.

    Estimator contract. To stay clonable by ``sklearn.base.clone`` (used
    by the refit paths above), the constructor arguments are exactly
    ``realmlp_params`` and ``estimator`` and they are stored unchanged:
    the sklearn rule that makes ``clone`` reconstruct an equivalent
    object. Fitted state (``_model``, ``classes_``,
    ``feature_names_in_``, ``n_features_in_``)
    lives in trailing-underscore attributes set by :meth:`fit` or
    :meth:`from_fitted`, never in ``__init__``. ``fit`` re-runs the
    training in a subprocess via :func:`_run_realmlp_worker`, so
    a cloned, unfitted wrapper refits correctly off the main process.

    Backward compat: instances pickled before the ``estimator`` param
    existed (prior-run RealMLP models) have no ``estimator`` instance
    attribute; the class-level default below makes them resolve to
    ``"realmlp"`` after unpickling, so their refit/predict paths are
    unchanged. The ``realmlp_params`` attribute name is likewise kept
    for both estimators, pickled models depend on it.

    The snapshotted attributes let schema checks
    (``_model_expected_features``) and ranking helpers work against the
    wrapper directly without ever touching torch.

    NOTE: clone-then-refit costs one full subprocess fit per call.
    ``train_final_model`` does this once (cheap); ``stack_models``
    does it once per CV fold (K subprocess fits, slow at scale, but
    correct). Prefer blending RealMLP/TabM over stacking them when fit
    time matters.
    """

    _estimator_type = "classifier"

    # Class-level fallback for instances unpickled from prior runs that
    # predate the ``estimator`` constructor param.
    estimator = "realmlp"

    def __init__(
        self,
        realmlp_params: dict[str, Any] | None = None,
        estimator: str = "realmlp",
    ) -> None:
        # Stored verbatim (not copied/normalized) so sklearn.clone's
        # post-construction identity check passes.
        self.realmlp_params = realmlp_params
        self.estimator = estimator

    @classmethod
    def from_fitted(
        cls,
        model: Any,
        feature_names: list[str],
        realmlp_params: dict[str, Any] | None = None,
        estimator: str = "realmlp",
    ) -> _RealMLPSubprocessModel:
        """Wrap an already-fitted model (the fit_realmlp/fit_tabm happy path)."""
        self = cls(realmlp_params=realmlp_params, estimator=estimator)
        self._attach_fitted(model, feature_names)
        return self

    def _attach_fitted(self, model: Any, feature_names: list[str]) -> None:
        self._model = model
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self.n_features_in_ = len(feature_names)
        classes = getattr(model, "classes_", None)
        if classes is not None:
            self.classes_ = np.asarray(classes)

    def _progress(self, msg: str) -> None:
        logger.debug("RealMLP: %s", msg)

    def fit(self, x: Any, y: Any) -> _RealMLPSubprocessModel:
        # Refit path (sklearn.clone → fit), used by train_final_model's
        # 100%-data retrain and stack_models' OOF folds. getattr covers
        # instances unpickled from runs that predate ``estimator``.
        estimator = getattr(self, "estimator", "realmlp")
        fitted = _run_realmlp_worker(
            payload={
                "x_train": x,
                "y_train": y,
                "realmlp_params": self.realmlp_params or {},
                "estimator": estimator,
            },
            mode="fit",
            label=f"fit_{'tabm' if estimator == 'tabm' else 'realmlp'} (refit)",
            progress=self._progress,
        )
        feature_names = list(getattr(x, "columns", range(np.asarray(x).shape[1])))
        self._attach_fitted(fitted, feature_names)  # type: ignore[arg-type]  # pandas column labels are typed loosely
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return _predict_realmlp_in_subprocess(
            model=self._model,
            x=x,
            kind="proba",
            progress=self._progress,
        )

    def predict(self, x: Any) -> np.ndarray:
        # Deriving the label from predict_proba is pure numpy and saves a
        # second inference pass. Map argmax back through classes_ when known.
        proba = self.predict_proba(x)
        idx = np.argmax(proba, axis=1)
        classes = getattr(self, "classes_", None)
        return classes[idx] if classes is not None else idx

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        # The constructor params, what sklearn.clone reads and feeds
        # back to __init__. extract_fit_params() records this as the
        # recipe's hyperparameters. The class-level ``estimator``
        # default resolves the attribute for pre-TabM pickles.
        return {
            "realmlp_params": self.realmlp_params,
            "estimator": self.estimator,
        }

    def set_params(self, **params: Any) -> _RealMLPSubprocessModel:
        if "realmlp_params" in params:
            self.realmlp_params = params["realmlp_params"]
        if "estimator" in params:
            self.estimator = params["estimator"]
        return self


async def fit_realmlp(
    ledger: Ledger,
    params: FitRealMLPParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a PyTabKit RealMLP-TD classifier. Classification-only.

    See :class:`FitRealMLPParams` for the architectural-diversity
    rationale. RealMLP normalizes its own inputs, so this tool does
    NOT wrap it in a StandardScaler, unlike fit_mlp / fit_logistic_
    regression. Categoricals are coerced to integer codes upstream
    (same pattern as fit_mlp).
    """
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_realmlp")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_realmlp",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    if not cls:
        return ToolResult(
            message=(
                "fit_realmlp is classification-only; the target column "
                "looks like regression. Use fit_random_forest or "
                "fit_xgboost for regression targets."
            ),
        )

    # Build the RealMLP estimator's params. n_cv defaults to 1 (single
    # fit) to parallel fit_lightgbm / fit_catboost; bump for smoother
    # OOF. User-supplied params override the tuned defaults, most
    # callers should leave that empty.
    user_params = dict(params.params or {})
    realmlp_params: dict[str, Any] = {
        "n_cv": params.n_cv,
        "random_state": 42,
        **user_params,
    }

    # GOVERNOR fitted in a fresh Python subprocess, for the reason below;
    # ds-tools fits in process, in the kit's child job (record 0005).
    # RealMLP runs through PyTorch
    # Lightning, whose Trainer installs SIGINT/SIGTERM handlers
    # expecting a clean main thread; under the MCP-server's
    # asyncio.to_thread → loop.run_until_complete → fit_realmlp path on
    # macOS ARM, those collide with libomp's worker-pool init and
    # SIGSEGV in __kmp_suspend_64. In-process mitigations (pin torch to
    # single-threaded; set OMP/MKL/OPENBLAS=1 before any torch import)
    # passed 600-row smoke tests but the 2026-05-28-20:53 s6e5 run hung
    # for 35+ minutes at production data size with the worker thread
    # silently os._exit(0)'d. Subprocess isolation gives Lightning a
    # clean main thread inside a process whose signal-handler slots no
    # one else has claimed, and the parent MCP-server process never
    # sees torch or libomp. A SIGSEGV inside the subprocess reaches us
    # as ``rc=-signal.SIGSEGV`` instead of killing the governor.
    # ds-tools gets that isolation from the kit's child job instead.
    fitted = await _fit_realmlp_in_subprocess(
        x_train=x_train,
        y_train=y_train,
        realmlp_params=realmlp_params,
        progress=progress,
    )
    progress("RealMLP fit complete, evaluating")

    # Wrap the fitted model so ALL inference runs in an isolated
    # subprocess. RealMLP's predict path constructs a Lightning Trainer
    # that spins up libomp's worker pool; running it in the parent MCP
    # process deadlocks (2026-05-30-11:46 s6e5 run hung ~2 hours at 0%
    # CPU scoring the model) or SIGSEGVs in ``__kmp_suspend_64``. An
    # in-parent ``torch.set_num_threads(1)`` pin prevented the SIGSEGV
    # but NOT the deadlock, so predict gets the same subprocess
    # isolation as fit. The wrapper is what we store, so every
    # downstream predict_proba (record_fit_as_best_if_better here,
    # plus calc_metrics / stacking / blending / submission later)
    # transparently routes through the subprocess. The parent never
    # imports torch. Pass realmlp_params so a later clone-then-refit
    # (train_final_model / stack_models) can rebuild the estimator.
    model = _RealMLPSubprocessModel.from_fitted(
        fitted,
        feature_names=list(x_train.columns),
        realmlp_params=realmlp_params,
    )

    await ledger.put("model", model)
    await ledger.put("model_realmlp", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_realmlp",
        fit_params=extract_fit_params(model),
    )

    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained RealMLP-TD (classification, n_cv={params.n_cv})"
            f"{encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_realmlp'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_tabm(
    ledger: Ledger,
    params: FitTabMParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a PyTabKit TabM classifier. Classification-only.

    See :class:`FitTabMParams` for the architectural-diversity
    rationale. Mirrors fit_realmlp exactly: TabM also runs through
    PyTorch Lightning, so fit and inference take the same path (see the
    comments in :func:`fit_realmlp`). TabM normalizes its own
    inputs, so no StandardScaler wrapping; categoricals are coerced to
    integer codes upstream.
    """
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_tabm")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_tabm",
    )
    x_train = encode_categoricals_as_codes(split.x_train)
    x_test = encode_categoricals_as_codes(split.x_test)
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder

    cls = _is_classification(y_train)
    if not cls:
        return ToolResult(
            message=(
                "fit_tabm is classification-only; the target column "
                "looks like regression. Use fit_random_forest or "
                "fit_xgboost for regression targets."
            ),
        )

    # Defaults from the s6e5 5th-place notebook's TabM config (tabm-mini
    # with k=32 parallel sub-models, 3 blocks, 40 epochs / patience 4).
    # User-supplied params override them.
    user_params = dict(params.params or {})
    tabm_params: dict[str, Any] = {
        "arch_type": "tabm-mini",
        "tabm_k": 32,
        "n_blocks": 3,
        "n_epochs": 40,
        "patience": 4,
        "batch_size": 512,
        "n_cv": params.n_cv,
        "random_state": 42,
        **user_params,
    }

    fitted = await _fit_realmlp_in_subprocess(
        x_train=x_train,
        y_train=y_train,
        realmlp_params=tabm_params,
        progress=progress,
        estimator="tabm",
        label="fit_tabm",
    )
    progress("TabM fit complete, evaluating")

    model = _RealMLPSubprocessModel.from_fitted(
        fitted,
        feature_names=list(x_train.columns),
        realmlp_params=tabm_params,
        estimator="tabm",
    )

    await ledger.put("model", model)
    await ledger.put("model_tabm", model)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    is_new_best, prior_best, prior_metric, score, metric_name = await record_fit_as_best_if_better(
        ledger,
        model=model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=list(x_train.columns),
        target_col=params.target_col,
        fit_tool="fit_tabm",
        fit_params=extract_fit_params(model),
    )

    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    split_note = format_split_note(split)
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Trained TabM (classification, "
            f"arch_type={tabm_params['arch_type']}, n_cv={params.n_cv})"
            f"{encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_tabm'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


async def fit_mlp(
    ledger: Ledger,
    params: FitMLPParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a StandardScaler + MLPClassifier pipeline. Classification-only.

    See :class:`FitMLPParams` for the stack-diversity rationale and
    leak-safety contract.
    """
    # Defaults tuned for stack-diversity, not standalone performance.
    model_params: dict[str, Any] = {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.001,
        "max_iter": 200,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 10,
        "random_state": 42,
        **(params.params or {}),
    }
    model_key = params.model_key
    oof_tool = model_key.replace("model_", "fit_", 1)
    return await _fit_scaled_pipeline(
        ledger,
        params,
        caller=oof_tool,
        model_key=model_key,
        display_name="MLPClassifier",
        kind="classification",
        estimator_builder=lambda: MLPClassifier(**model_params),
        progress_detail=f", hidden={model_params['hidden_layer_sizes']}",
        wrong_target_msg=(
            "fit_mlp is classification-only; the target column looks "
            "like regression. Use fit_random_forest or fit_xgboost "
            "for regression targets."
        ),
        progress_cb=progress_cb,
    )


def _build_linear_regressor(
    regularization: str,
    alpha: float,
    l1_ratio: float,
    user_params: dict[str, Any],
) -> Any:
    """Construct the sklearn regressor for the chosen regularization."""
    if regularization == "none":
        return LinearRegression(**user_params)
    if regularization == "ridge":
        return Ridge(alpha=alpha, random_state=42, **user_params)
    if regularization == "lasso":
        return Lasso(alpha=alpha, random_state=42, **user_params)
    if regularization == "elasticnet":
        return ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            random_state=42,
            **user_params,
        )
    msg = f"Unknown regularization: {regularization!r}"
    raise ValueError(msg)


async def fit_linear_regression(
    ledger: Ledger,
    params: FitLinearRegressionParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a StandardScaler + LinearRegression pipeline for regression.

    Regression-only. Linear models are scale-sensitive, so the tool
    composes a scaler and the regressor into a sklearn Pipeline
    automatically, the caller can treat it like any other fit_* tool.
    Classification targets are rejected with a clear error (this tool
    is regressor-only; use fit_logistic_regression instead).
    """
    user_params = dict(params.params or {})
    reg_note = (
        f"regularization={params.regularization}"
        + (f", alpha={params.alpha}" if params.regularization != "none" else "")
        + (f", l1_ratio={params.l1_ratio}" if params.regularization == "elasticnet" else "")
    )
    return await _fit_scaled_pipeline(
        ledger,
        params,
        caller="fit_linear_regression",
        model_key="model_linear_regression",
        display_name="LinearRegression",
        kind="regression",
        estimator_builder=lambda: _build_linear_regressor(
            params.regularization,
            params.alpha,
            params.l1_ratio,
            user_params,
        ),
        kind_detail=reg_note,
        wrong_target_msg=(
            "fit_linear_regression is regression-only; the target column "
            "looks like classification. Use fit_logistic_regression for "
            "classification targets."
        ),
        progress_cb=progress_cb,
    )


# Default hyperparameter grids per model_type. Tuned to land in the ~25-
# combination range so a 3- or 5-fold CV completes quickly even on small
# data. Callers can override via ``param_grid``; most shouldn't bother.
_DEFAULT_GRIDS_CLS: dict[str, dict[str, list[Any]]] = {
    "xgboost": {
        "n_estimators": [100, 300],
        "max_depth": [3, 6, 10],
        "learning_rate": [0.05, 0.1, 0.2],
    },
    "lightgbm": {
        "n_estimators": [100, 300],
        "num_leaves": [31, 63],
        "learning_rate": [0.05, 0.1],
        "min_child_samples": [5, 20],
    },
    "catboost": {
        "iterations": [200, 500],
        "depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
    },
    "random_forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 30],
        "min_samples_leaf": [1, 2, 4],
    },
    "decision_tree": {
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["gini", "entropy"],
    },
    "histgb": {
        "max_iter": [100, 300],
        "max_depth": [3, 6, 10],
        "learning_rate": [0.05, 0.1, 0.2],
    },
    "knn": {
        "classifier__n_neighbors": [3, 5, 9, 15],
        "classifier__weights": ["uniform", "distance"],
    },
    "logistic_regression": {
        # Grid is on the pipeline's inner classifier, sklearn's step-prefix
        # syntax is ``classifier__<param>``.
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "classifier__class_weight": [None, "balanced"],
    },
}

_DEFAULT_GRIDS_REG: dict[str, dict[str, list[Any]]] = {
    "xgboost": _DEFAULT_GRIDS_CLS["xgboost"],
    "lightgbm": _DEFAULT_GRIDS_CLS["lightgbm"],
    "catboost": _DEFAULT_GRIDS_CLS["catboost"],
    "random_forest": _DEFAULT_GRIDS_CLS["random_forest"],
    "decision_tree": {
        # DecisionTreeRegressor uses a different criterion set than classifier.
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["squared_error", "absolute_error"],
    },
    "histgb": _DEFAULT_GRIDS_CLS["histgb"],
    "knn": {
        "regressor__n_neighbors": [3, 5, 9, 15],
        "regressor__weights": ["uniform", "distance"],
    },
    "linear_regression": {
        # Grid is on the pipeline's inner regressor, sklearn's step-prefix
        # syntax is ``regressor__<param>``. Ridge alpha sweep covers five
        # orders of magnitude, which is the practical range before the
        # model collapses to the intercept or ignores regularization.
        "regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    # logistic_regression is classifier-only, excluded.
}


def _build_grid_search_estimator(
    model_type: str,
    cls: bool,
    has_cat: bool,
    n_classes: int,
    cat_feature_names: list[str] | None = None,
) -> tuple[Any, str]:
    """Return ``(estimator, model_cls_name)`` for the chosen model_type.

    The estimator is a sklearn-compatible object (Pipeline for
    logistic_regression so scaling is applied inside the CV loop rather
    than once upfront, avoiding leakage from fit statistics into
    validation folds).
    """
    if model_type == "xgboost":
        cat_params = {"enable_categorical": True, "tree_method": "hist"} if has_cat else {}
        if cls:
            eval_metric = "mlogloss" if n_classes > 2 else "logloss"
            return XGBClassifier(
                random_state=42,
                eval_metric=eval_metric,
                **cat_params,
            ), "XGBClassifier"
        return XGBRegressor(random_state=42, **cat_params), "XGBRegressor"
    if model_type == "lightgbm":
        if cls:
            return LGBMClassifier(
                random_state=42,
                verbose=-1,
            ), "LGBMClassifier"
        return LGBMRegressor(random_state=42, verbose=-1), "LGBMRegressor"
    if model_type == "catboost":
        # NOTE: cat_features is intentionally NOT set on the constructor
        # here. sklearn.clone(), used internally by GridSearchCV /
        # cross_val_score for every fold and the post-CV refit, refuses
        # a CatBoost estimator whose constructor received cat_features
        # ("Cannot clone object ... as the constructor either does not
        # set or modifies parameter cat_features"). Pass cat_features
        # via .fit(X, y, cat_features=...) instead, the caller does
        # that via grid_search's fit_params dispatch.
        catboost_params: dict[str, Any] = {"random_seed": 42, "verbose": 0}
        if cls:
            return CatBoostClassifier(**catboost_params), "CatBoostClassifier"
        return CatBoostRegressor(**catboost_params), "CatBoostRegressor"
    if model_type == "random_forest":
        if cls:
            return RandomForestClassifier(
                random_state=42,
                n_jobs=-1,
            ), "RandomForestClassifier"
        return RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
        ), "RandomForestRegressor"
    if model_type == "decision_tree":
        if cls:
            return DecisionTreeClassifier(random_state=42), "DecisionTreeClassifier"
        return DecisionTreeRegressor(random_state=42), "DecisionTreeRegressor"
    if model_type == "histgb":
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        if cls:
            return HistGradientBoostingClassifier(random_state=42), "HistGradientBoostingClassifier"
        return HistGradientBoostingRegressor(random_state=42), "HistGradientBoostingRegressor"
    if model_type == "knn":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        step_name = "classifier" if cls else "regressor"
        estimator_cls = KNeighborsClassifier if cls else KNeighborsRegressor
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (step_name, estimator_cls(n_jobs=-1)),
            ]
        )
        return pipeline, f"Pipeline(StandardScaler + {estimator_cls.__name__})"
    if model_type == "logistic_regression":
        if not cls:
            msg = (
                "logistic_regression is classification-only; the target "
                "looks like regression. Use random_forest/xgboost for "
                "regression grid search instead."
            )
            raise ValueError(msg)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        random_state=42,
                        max_iter=1000,
                    ),
                ),
            ]
        )
        return pipeline, "Pipeline(StandardScaler + LogisticRegression)"
    if model_type == "linear_regression":
        if cls:
            msg = (
                "linear_regression is regression-only; the target looks "
                "like classification. Use logistic_regression for "
                "classification grid search instead."
            )
            raise ValueError(msg)
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(random_state=42)),
            ]
        )
        return pipeline, "Pipeline(StandardScaler + Ridge)"
    msg = f"Unknown model_type: {model_type!r}"
    raise ValueError(msg)


async def grid_search(
    ledger: Ledger,
    params: GridSearchParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Run GridSearchCV over the selected model_type, with an auto-chosen
    default grid when ``param_grid`` is omitted.

    Supports xgboost, lightgbm, catboost, random_forest, decision_tree,
    logistic_regression (classification-only), and linear_regression
    (regression-only, Ridge alpha sweep). The default grid for each lands at ~20-30
    combinations × 3-fold CV, which completes quickly on small-to-medium
    tabular data. Callers can supply ``param_grid`` to narrow or widen
    the search, most shouldn't.
    """
    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "grid_search")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    from governor_ds_tools.tools._helpers import (
        reject_if_cv_on_resampled,
    )

    cv_err = await reject_if_cv_on_resampled(ledger, params.dataset, "grid_search")
    if cv_err:
        return ToolResult(message=cv_err, refusal_code=CV_ON_RESAMPLED)

    # Split first so the search + refit happen on x_train and the
    # holdout score is comparable to fit_*'s reported test metric.
    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="grid_search",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    feature_cols = list(x_train.columns)
    has_cat = any(str(dtype) == "category" for dtype in x_train.dtypes)
    # sklearn models (RF/DT/LR) can't read pandas category dtype.
    if params.model_type in {
        "random_forest",
        "decision_tree",
        "logistic_regression",
        "linear_regression",
    }:
        x_train = encode_categoricals_as_codes(x_train)
        x_test = encode_categoricals_as_codes(x_test)

    cls = _is_classification(y_train)
    n_classes = int(pd.Series(y_train).nunique()) if cls else 0
    cat_feature_names = categorical_column_names(x_train)
    try:
        base, _model_cls = _build_grid_search_estimator(
            params.model_type,
            cls,
            has_cat,
            n_classes,
            cat_feature_names=cat_feature_names,
        )
    except ValueError as exc:
        return ToolResult(message=f"Error: {exc}")

    # Resolve the grid: user override wins, otherwise auto-default.
    if params.param_grid is not None:
        grid = dict(params.param_grid)
    else:
        source = _DEFAULT_GRIDS_CLS if cls else _DEFAULT_GRIDS_REG
        if params.model_type not in source:
            return ToolResult(
                message=(
                    f"No default grid registered for model_type="
                    f"{params.model_type!r} on {'classification' if cls else 'regression'} "
                    f"targets. Supply an explicit param_grid."
                )
            )
        grid = dict(source[params.model_type])

    # XGBoost's deprecated params leak through user overrides.
    if params.model_type == "xgboost":
        grid = _clean_xgb_params(grid)

    # Runaway-guard: the only reason to reject here is a pathological grid
    # size, common "thorough" grids run 100-500 combinations without
    # trouble. 1,440 (= 2⁵·3²·5) is large enough that any common grid
    # passes (e.g. 5×5×5×4×3 = 1,500 just exceeds it; 6×6×6×3 = 648 well
    # under; 4×4×4×4×4 = 1,024 under) while still catching runaway cases
    # where the caller accidentally requested a four-figure grid.
    from sklearn.model_selection import ParameterGrid

    grid_size = len(ParameterGrid(grid))
    runaway_threshold = 1_440
    if grid_size > runaway_threshold:
        return ToolResult(
            message=(
                f"Error: param_grid has {grid_size} combinations, past the "
                f"{runaway_threshold:,}-combination runaway guard, which "
                f"would fit {grid_size * 3:,} models under 3-fold CV. Narrow "
                f"the grid or split into multiple focused searches."
            )
        )

    from governor_ds_tools.tools._helpers import (
        resolve_sklearn_scorer,
        unflip_sklearn_score,
    )

    configured_metric = await _get_target_metric(ledger)
    sklearn_scorer = resolve_sklearn_scorer(configured_metric)
    # The display name we use in best-model bookkeeping and message
    # output, keep the workflow-level short form ("rmse") regardless
    # of the sklearn-internal scorer name.
    gs_metric_name = configured_metric or "score"
    from governor_ds_tools.tools._helpers import build_cv_strategy

    cv_strategy, cv_groups, cv_label = build_cv_strategy(
        n_splits=3,
        is_classification=cls,
        groups=split.groups_train,
    )

    progress(
        f"running GridSearchCV ({params.model_type}): {grid_size} combinations x {cv_label} "
        f"on {len(x_train):,} rows x {x_train.shape[1]} features, scoring={sklearn_scorer}"
    )
    # refit=True (default) → best_estimator_ trains on x_train after CV
    # picks the winning params, leaving x_test genuinely unseen for the
    # post-search holdout score.
    gs = GridSearchCV(base, grid, cv=cv_strategy, scoring=sklearn_scorer, n_jobs=-1)
    # CatBoost wants ``cat_features`` at fit time, not constructor time
    # (see ``_build_grid_search_estimator``). GridSearchCV forwards extra
    # kwargs to each fold's ``estimator.fit`` and to the post-CV refit.
    gs_fit_kwargs: dict[str, Any] = {"groups": cv_groups}
    if params.model_type == "catboost" and cat_feature_names:
        gs_fit_kwargs["cat_features"] = list(cat_feature_names)
    gs.fit(x_train, y_train, **gs_fit_kwargs)
    # sklearn scorer returns -rmse for "neg_root_mean_squared_error";
    # flip back so the displayed number is the natural metric.
    cv_score = (
        unflip_sklearn_score(sklearn_scorer, gs.best_score_)
        if sklearn_scorer is not None
        else float(gs.best_score_)
    )
    progress(
        f"GridSearchCV complete, CV {gs_metric_name}: {cv_score:.4f}, "
        f"best params: {gs.best_params_}"
    )

    model_ledger_key = f"model_{params.model_type}"
    await ledger.put("model", gs.best_estimator_)
    await ledger.put(model_ledger_key, gs.best_estimator_)
    best_params = gs.best_params_
    # Persist the split so downstream tools reuse it.
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    # Score on the held-out 20% via the same helper fit_* uses so the
    # number entered into best_model tracking is methodology-comparable.
    (
        is_new_best,
        prior_best,
        prior_metric,
        holdout_score,
        metric_name,
    ) = await record_fit_as_best_if_better(
        ledger,
        model=gs.best_estimator_,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=feature_cols,
        target_col=params.target_col,
        fit_tool="grid_search",
        fit_params={
            "model_type": params.model_type,
            "search_space": params.param_grid,
            "best_params": dict(best_params),
        },
    )

    default_note = " (default grid)" if params.param_grid is None else ""
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=holdout_score,
    )
    split_note = format_split_note(split)
    return ToolResult(
        message=(
            f"GridSearchCV ({params.model_type}) complete, {grid_size} combinations "
            f"x 3-fold CV{default_note}{split_note}. "
            f"Test {metric_name}: {holdout_score:.4f} (CV mean: {cv_score:.4f}). "
            f"Best params: {best_params}. "
            f"Stored as 'model' and '{model_ledger_key}'.{best_note}"
        ),
        metrics={metric_name: round(float(holdout_score), 6)},
    )


async def blend_models(
    ledger: Ledger,
    params: BlendModelsParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Blend predictions from multiple models using soft voting.

    Evaluates on the held-out test split (``test_data`` in the ledger) so the
    reported metric is an honest estimate of generalisation performance.  Falls
    back to the full dataset when no test split is available.
    """
    from governor_ds_tools.tools._helpers import (
        prepare_tree_features,
        reject_if_best_model_stale,
    )

    for model_ref in params.models:
        stale_err = await reject_if_best_model_stale(ledger, model_ref, "blend_models")
        if stale_err:
            return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    progress = progress_cb or _noop_progress

    # Prefer the held-out test split for evaluation; fall back to full dataset.
    try:
        df: pd.DataFrame = await ledger.get("test_data")
        eval_source = "test_data"
    except KeyError:
        df = await ledger.get(params.dataset)
        eval_source = params.dataset

    y = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="blend_models",
    )
    x = df[feature_cols]

    models = []
    model_names = []
    for ref in params.models:
        m = await ledger.get(ref)
        models.append(m)
        model_names.append(ref)

    cls = _is_classification(y)

    # Bundle-aware schema check + predict dispatch. Stacking bundles
    # and seed-ensemble bundles are dict-shaped, so the plain
    # ``feature_names_in_`` / ``feature_name_`` attribute checks below
    # silently skip them and the eventual ``m.predict_proba(x)`` call
    # blows up with AttributeError. Route those bundles through the
    # same helpers calc_metrics / eval_report already use.
    from governor_ds_tools.tools.evaluation import (
        _check_feature_schema,
        _is_seed_ensemble,
        _is_stacking_bundle,
        _predict_seed_ensemble,
        _predict_seed_ensemble_proba,
        _predict_stacking_bundle,
        _predict_stacking_bundle_proba,
    )

    # Verify all single-model entries were trained on compatible
    # features. Bundles are skipped here, their per-base column
    # alignment happens inside the bundle predict helpers. Delegate to
    # the canonical ``_check_feature_schema`` (the same helper
    # calc_metrics uses) rather than maintaining a parallel ad-hoc
    # check: that ad-hoc check did byte-equal name comparison, which
    # produced false-positive refusals on LightGBM models whose stored
    # ``feature_name_`` has whitespace sanitized to underscores (e.g.
    # ``LapTime_(s)`` for a column the dataset still calls ``LapTime
    # (s)``). LightGBM accepts either at predict time, but the ad-hoc
    # check refused them, breaking blend_models on every run that had
    # whitespace-bearing column names. The 2026-05-28-22:23 s6e5 run
    # hit this twice (calls 124 and 127).
    for name, m in zip(model_names, models, strict=True):
        if _is_stacking_bundle(m) or _is_seed_ensemble(m):
            continue
        schema_err = _check_feature_schema(m, list(x.columns), "blend_models")
        if schema_err is not None:
            # _check_feature_schema's message is the cross-tool standard
            # (lists missing + extra columns explicitly); prepend the
            # model name so the caller knows which base is the problem.
            return ToolResult(
                message=schema_err.replace(
                    "blend_models received",
                    f"blend_models: model {name!r} received",
                    1,
                ),
            )

    def _proba_one(m: Any) -> Any:
        if _is_stacking_bundle(m):
            return _predict_stacking_bundle_proba(m, x)
        if _is_seed_ensemble(m):
            return _predict_seed_ensemble_proba(m, x)
        return m.predict_proba(x)

    def _pred_one(m: Any) -> Any:
        if _is_stacking_bundle(m):
            return _predict_stacking_bundle(m, x)
        if _is_seed_ensemble(m):
            return _predict_seed_ensemble(m, x)
        return m.predict(x)

    progress(
        f"blending {len(models)} models ({', '.join(model_names)}) "
        f"on {len(x):,} rows ({eval_source}), "
        f"mode={'classification' if cls else 'regression'}"
    )

    # Resolve the metric the workflow is optimizing, then score the
    # blend against it via compute_report_metrics. Replaces a hardcoded
    # accuracy/balanced_accuracy/r2 branch that silently ignored
    # roc_auc and any other configured metric, the 2026-05-20 F1
    # pit-stop run hit this when its --metric=roc_auc blend reported
    # accuracy by accident.
    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
    )

    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification=cls)

    use_rank = getattr(params, "mode", "average") == "rank_average"

    if use_rank:
        from scipy.stats import rankdata

        if cls:
            proba_list = [_proba_one(m) for m in models]
            n_samples = proba_list[0].shape[0]
            n_classes = proba_list[0].shape[1] if proba_list[0].ndim == 2 else 1
            if n_classes > 1:
                ranked = np.zeros((len(proba_list), n_samples, n_classes))
                for i, p in enumerate(proba_list):
                    for c in range(n_classes):
                        ranked[i, :, c] = rankdata(p[:, c]) / n_samples
                avg_ranked_proba = np.mean(ranked, axis=0)
            else:
                avg_ranked_proba = np.mean(
                    [rankdata(p) / n_samples for p in proba_list],
                    axis=0,
                )
            y_pred = (
                np.argmax(avg_ranked_proba, axis=1)
                if avg_ranked_proba.ndim == 2
                else (avg_ranked_proba > 0.5).astype(int)
            )
            computed = compute_report_metrics(
                [metric_name],
                y,
                y_pred,
                is_classification=True,
                y_proba=avg_ranked_proba,
            )
        else:
            pred_list = [_pred_one(m) for m in models]
            n = len(pred_list[0])
            rank_avg = np.mean(
                [rankdata(p) / n for p in pred_list],
                axis=0,
            )
            y_pred = rank_avg
            computed = compute_report_metrics(
                [metric_name],
                y,
                y_pred,
                is_classification=False,
            )
    elif cls:
        proba_list = [_proba_one(m) for m in models]
        avg_proba = np.mean(proba_list, axis=0)
        y_pred = np.argmax(avg_proba, axis=1)
        computed = compute_report_metrics(
            [metric_name],
            y,
            y_pred,
            is_classification=True,
            y_proba=avg_proba,
        )
    else:
        pred_list = [_pred_one(m) for m in models]
        y_pred = np.mean(pred_list, axis=0)
        computed = compute_report_metrics(
            [metric_name],
            y,
            y_pred,
            is_classification=False,
        )
    score = float(computed.get(metric_name, 0.0))

    await ledger.put("blend_predictions", y_pred)
    return ToolResult(
        message=f"Blended {len(models)} models ({', '.join(model_names)}). {metric_name}: {score:.4f}.",
        metrics={metric_name: round(score, 6)},
    )


async def rank_average_ensembles(
    ledger: Ledger,
    params: RankAverageEnsemblesParams,
) -> ToolResult:
    """Rank-average the holdout outputs of two or more fitted ensembles.

    Reads ``{name}_oof`` (written by logit_stack / hill_climb_ensemble)
    for each requested ensemble, rank-transforms each output column
    (``rankdata(p)/n``, same recipe as blend_models' rank branch) and
    averages the ranks. The two ensembles see the same base OOFs but
    combine them differently (learned linear weights vs greedy
    selection), so their residual disagreement is exactly what rank
    averaging smooths, the 5th-place s6e5 finishing trick.

    Also rank-averages the paired ``{name}_pred`` unlabeled-test arrays
    into ``rank_average_pred`` when all are present and aligned.

    The output is an average of RANKS, not calibrated probabilities:
    only ranking metrics (roc_auc, average_precision) are meaningful on
    it. Thresholding it for accuracy/F1 produces garbage.
    """
    from scipy.stats import rankdata

    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
    )

    names = params.ensembles or ["logit_stack", "hill_climb"]
    if len(names) < 2:
        return ToolResult(
            message="Error: rank_average_ensembles needs at least 2 ensembles.",
        )

    oofs: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in names:
        try:
            oofs.append(await ledger.get(f"{name}_oof"))
        except KeyError:
            missing.append(f"{name}_oof")
    if missing:
        return ToolResult(
            message=(
                f"Error: missing ensemble OOF keys {missing}. Run the "
                f"corresponding ensembling tools first (logit_stack stores "
                f"'logit_stack_oof', hill_climb_ensemble stores "
                f"'hill_climb_oof'), both must have run in this iteration."
            ),
        )

    y_ref = np.asarray(oofs[0]["y_test"])
    for name, oof in zip(names[1:], oofs[1:], strict=True):
        y = np.asarray(oof["y_test"])
        if y.shape != y_ref.shape or not np.array_equal(y, y_ref):
            return ToolResult(
                message=(
                    f"Error: holdout y mismatch between {names[0]!r} and "
                    f"{name!r}, the ensembles were scored on different "
                    f"holdouts. Re-run both ensembling tools in the same "
                    f"iteration so they share a split."
                ),
            )

    cls = all("y_proba" in oof for oof in oofs)
    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification=cls)
    n = len(y_ref)

    if cls:
        proba_list = [np.asarray(oof["y_proba"]) for oof in oofs]
        n_classes = proba_list[0].shape[1] if proba_list[0].ndim == 2 else 1
        if n_classes > 1:
            ranked = np.zeros((len(proba_list), n, n_classes))
            for i, p in enumerate(proba_list):
                for c in range(n_classes):
                    ranked[i, :, c] = rankdata(p[:, c]) / n
            avg_ranked = np.mean(ranked, axis=0)
        else:
            avg_ranked = np.mean(
                [rankdata(np.ravel(p)) / n for p in proba_list],
                axis=0,
            )
        y_pred = (
            np.argmax(avg_ranked, axis=1)
            if avg_ranked.ndim == 2
            else (avg_ranked > 0.5).astype(int)
        )
        computed = compute_report_metrics(
            [metric_name],
            y_ref,
            y_pred,
            is_classification=True,
            y_proba=avg_ranked,
        )
    else:
        # Mixed-schema tolerance: cls is False when ANY ensemble lacks
        # y_proba, but the others may still carry only y_proba (e.g.
        # logit_stack fell back to y_pred because one base model had no
        # predict_proba while hill_climb's selection all did). Derive a
        # 1-D rankable vector from whichever key each OOF has instead
        # of crashing on the missing 'y_pred'.
        def _rankable(oof: dict[str, Any]) -> np.ndarray:
            if "y_pred" in oof:
                return np.ravel(np.asarray(oof["y_pred"]))
            p = np.asarray(oof["y_proba"])
            if p.ndim == 2 and p.shape[1] == 2:
                return p[:, 1]
            if p.ndim == 2:
                return np.argmax(p, axis=1)
            return np.ravel(p)

        pred_list = [_rankable(oof) for oof in oofs]
        y_pred = np.mean([rankdata(p) / n for p in pred_list], axis=0)
        computed = compute_report_metrics(
            [metric_name],
            y_ref,
            y_pred,
            is_classification=False,
        )
    score = float(computed.get(metric_name, 0.0))

    # Rank-average the paired unlabeled-test prediction arrays.
    pred_arrays: list[np.ndarray] = []
    pred_missing: list[str] = []
    for name in names:
        try:
            pred_arrays.append(np.asarray(await ledger.get(f"{name}_pred")))
        except KeyError:
            pred_missing.append(f"{name}_pred")
    pred_note = ""
    if not pred_missing:
        lengths = {a.shape[0] for a in pred_arrays}
        if len(lengths) == 1:
            n_pred = lengths.pop()
            if (
                all(a.ndim == 2 for a in pred_arrays)
                and len({a.shape for a in pred_arrays}) == 1
                and pred_arrays[0].shape[1] > 1
            ):
                k = pred_arrays[0].shape[1]
                ranked_p = np.zeros((len(pred_arrays), n_pred, k))
                for i, a in enumerate(pred_arrays):
                    for c in range(k):
                        ranked_p[i, :, c] = rankdata(a[:, c]) / n_pred
                rank_pred = np.mean(ranked_p, axis=0)
            else:
                flat = [
                    a[:, 1] if (a.ndim == 2 and a.shape[1] == 2) else np.ravel(a)
                    for a in pred_arrays
                ]
                rank_pred = np.mean(
                    [rankdata(p) / n_pred for p in flat],
                    axis=0,
                )
            await ledger.put("rank_average_pred", rank_pred)
            pred_note = (
                f" Rank-averaged predictions on {n_pred:,} unlabeled rows "
                f"stored as 'rank_average_pred'."
            )
        else:
            pred_note = (
                " WARNING: unlabeled-test prediction arrays have mismatched "
                "lengths, 'rank_average_pred' not stored."
            )
    else:
        pred_note = (
            f" Note: {pred_missing} not in ledger, no unlabeled-test predictions to rank-average."
        )

    bundle = {
        "rank_average_of": names,
        "is_classification": cls,
    }
    await ledger.put("rank_average_ensembles", bundle)

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        bundle,
        score,
        metric_name,
        all_metrics={metric_name: score},
        feature_columns=[],
        target_col=params.target_col,
        fit_tool="rank_average_ensembles",
        fit_params={"ensembles": names},
    )
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    return ToolResult(
        message=(
            f"Rank-averaged {len(names)} ensembles ({', '.join(names)}). "
            f"Holdout {metric_name}: {score:.4f}.{pred_note}{best_note} "
            f"CAUTION: the outputs are averaged RANKS, not calibrated "
            f"probabilities, only ranking metrics (roc_auc, "
            f"average_precision) are meaningful; do not threshold them "
            f"for accuracy/F1."
        ),
        metrics={metric_name: round(score, 6)},
    )


async def _resolve_best_base_model(
    ledger: Ledger,
    base_names: list[str],
    progress: Callable[[str], None],
) -> tuple[Any | None, str, float]:
    """Pick the highest-scoring base model from a blend's constituents.

    Returns ``(model_object, ledger_key, score)`` or ``(None, "", 0.0)``
    if no base model could be loaded.
    """
    try:
        manifest: dict[str, Any] = await ledger.get("_oof_manifest")
    except KeyError:
        return None, "", 0.0

    scored: list[tuple[str, float]] = []
    for name in base_names:
        # Skip prior-run keys (e.g. "2026-06-10-.../fit_lightgbm")
        if "/" in name:
            continue
        entry = manifest.get("models", {}).get(name)
        if entry is not None:
            scored.append((name, float(entry.get("score", 0.0))))

    if not scored:
        return None, "", 0.0

    from governor_ds_tools.tools._helpers import _metric_is_lower_better

    metric_name = manifest["models"][scored[0][0]].get("metric_name", "roc_auc")
    if _metric_is_lower_better(metric_name):
        scored.sort(key=lambda t: t[1])
    else:
        scored.sort(key=lambda t: t[1], reverse=True)

    for manifest_key, score in scored:
        # Map manifest key → candidate ledger keys.
        #   fit_lightgbm   → model_lightgbm
        #   fit_knn        → model_knn
        #   optuna_search  → model_optuna_search (fallback)
        # optuna_search / grid_search store their model under
        # model_{model_type} (e.g. model_lightgbm), not
        # model_optuna_search.  We can't know model_type from the
        # manifest alone, but the corresponding fit_* entry shares
        # the same ledger key, and since we iterate by score, we'll
        # usually resolve via the fit_* entry first.  As a fallback,
        # try all model_* keys whose suffix matches a manifest model
        # that used the same underlying estimator family.
        #
        # Use entry["fit_tool"] (bare name) rather than manifest_key,
        # which may carry an iteration suffix (e.g. fit_lgbm_iter2).
        entry = manifest["models"][manifest_key]
        bare = entry.get("fit_tool", manifest_key)
        candidates = []
        if bare.startswith("fit_"):
            candidates.append(f"model_{bare[4:]}")
        candidates.append(f"model_{bare}")

        for ledger_key in candidates:
            try:
                obj = await ledger.get(ledger_key)
                if obj is not None:
                    return obj, ledger_key, score
            except KeyError:
                continue

    return None, "", 0.0


async def train_final_model(
    ledger: Ledger,
    params: TrainFinalModelParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Retrain a model on 100% of the data for maximum performance."""
    from governor_ds_tools.tools._helpers import (
        prepare_tree_features,
        reject_if_best_model_stale,
    )

    stale_err = await reject_if_best_model_stale(
        ledger,
        params.model,
        "train_final_model",
    )
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    progress = progress_cb or _noop_progress

    df: pd.DataFrame = await ledger.get(params.dataset)
    y = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="train_final_model",
    )
    x = df[feature_cols]

    y, _label_encoder = _auto_encode_target(y)

    model = await ledger.get(params.model)

    # Stacked-model bundles are dict({"meta": ..., "base_models": [...]}),
    # not sklearn estimators, they cannot be retrained in a single fit
    # because the meta-learner was fitted on out-of-fold predictions from
    # a CV split. Retraining a stack end-to-end would require re-running
    # the OOF procedure on 100% of data, which train_final_model doesn't
    # do. Reject cleanly so the specialist picks a concrete base model
    # (e.g. 'model_catboost') or falls back to signalling success without
    # a retrained ensemble.
    if isinstance(model, dict) and "base_models" in model and "meta" in model:
        return ToolResult(
            message=(
                f"Error: {params.model!r} is a stacked-model bundle (meta + "
                f"{len(model['base_models'])} base models), not a single "
                f"estimator. train_final_model retrains one model on 100% of "
                f"data; a stack's meta-learner needs a fresh out-of-fold pass "
                f"to remain valid and this tool doesn't do that. Either pass "
                f"a concrete base-model key (e.g. 'model_catboost', "
                f"'model_xgboost') or signal success without a final retrain."
            ),
        )
    if isinstance(model, dict) and (
        "logit_stack_meta" in model or "hill_climb_weights" in model or "rank_average_of" in model
    ):
        if "logit_stack_meta" in model:
            bundle_type = "logit_stack"
            base_names = model.get("logit_stack_base_models")
        elif "hill_climb_weights" in model:
            bundle_type = "hill_climb_ensemble"
            base_names = list(model.get("hill_climb_weights", {}).keys())
        else:
            # rank_average_ensembles bundle: its "bases" are ensemble
            # names (logit_stack / hill_climb), not manifest models, so
            # _resolve_best_base_model below will find none and return
            # the actionable pass-a-concrete-base-model error instead
            # of crashing on a dict.
            bundle_type = "rank_average_ensembles"
            base_names = list(model.get("rank_average_of", []))
        resolved_model, resolved_key, resolved_score = await _resolve_best_base_model(
            ledger,
            base_names or [],
            progress,
        )
        if resolved_model is None:
            bases_str = ", ".join(base_names or ["(none)"])
            return ToolResult(
                message=(
                    f"Error: {params.model!r} is a {bundle_type} bundle and "
                    f"cannot be retrained directly. Tried to auto-resolve to "
                    f"the best base model but none could be loaded from the "
                    f"ledger. Base models: [{bases_str}]. Pass a concrete "
                    f"base-model key (e.g. 'model_lightgbm') instead."
                ),
            )
        progress(f"resolved {bundle_type} → {resolved_key} (score={resolved_score:.4f})")
        model = resolved_model
    # Seed-ensemble bundles have N copies of one architecture, no meta.
    # Each base was originally fit on the 80/20 training split; retraining
    # "on 100% of data" means refitting each seed on the full set so the
    # final deliverable includes the holdout rows the in-flight ensemble
    # never saw. This was the 2026-05-29-03-31 s6e5 run's broken path:
    # fit_seed_ensemble produced a 0.9462 bundle, train_final_model
    # refused with "is already the final artifact", and the final
    # deliverable fell back to whichever single base had been the prior
    # best, losing the seed-ensemble's variance-reduction gain.
    if isinstance(model, dict) and model.get("mode") == "seed_ensemble":
        bundle = model
        new_bases: list[Any] = []
        n_seeds = len(bundle["base_models"])
        bundle_kind = bundle.get("model_type", "?")
        progress(
            f"retraining seed-ensemble bundle "
            f"({n_seeds} × {bundle_kind}) on 100% of data "
            f"({len(df):,} rows × {x.shape[1]} features)"
        )
        for i, base in enumerate(bundle["base_models"], start=1):
            fresh_base = _clone_without_early_stopping(base)
            fresh_base.fit(x, y)
            # Mirror fit_seed_ensemble: CatBoost doesn't auto-populate
            # feature_names_in_, so stamp it here for downstream schema
            # checks and column-alignment helpers.
            if bundle_kind == "catboost":
                _set_catboost_feature_names(fresh_base, list(x.columns))
            new_bases.append(fresh_base)
            progress(f"  base {i}/{n_seeds} retrained on full data")

        # feature_names_in_ from the first base, all bases are identical
        # architectures, so any one would do (mirrors fit_seed_ensemble).
        first = new_bases[0]
        if hasattr(first, "feature_names_in_"):
            feature_names_in_ = list(first.feature_names_in_)
        elif hasattr(first, "feature_name_"):
            feature_names_in_ = list(first.feature_name_())
        else:
            feature_names_in_ = list(x.columns)

        final_bundle = {
            "mode": "seed_ensemble",
            "base_models": new_bases,
            "is_classification": bundle["is_classification"],
            "n_classes": bundle.get("n_classes"),
            "model_type": bundle_kind,
            "seeds": bundle.get("seeds"),
            "feature_names_in_": np.asarray(feature_names_in_),
        }
        await ledger.put("final_model", final_bundle)
        # Same sentinel as the single-fit branch, final_model was
        # trained on every row including any in test_data, so scoring
        # it on test_data is a trivial 1.0; calc_metrics keys on this
        # flag to refuse the nonsensical comparison upfront.
        await ledger.put("_final_model_trained_on_all_rows", True)

        return ToolResult(
            message=(
                f"Retrained seed-ensemble bundle ({n_seeds} × {bundle_kind}) "
                f"on 100% of data ({len(df)} rows). Stored as 'final_model'."
            ),
        )

    model_cls_name = type(model).__name__

    # Train on 100% of data so there is no validation split, strip
    # any early-stopping params that would otherwise demand one. See
    # ``_clone_without_early_stopping`` for the Pipeline-clone rationale.
    fresh = _clone_without_early_stopping(model)

    progress(
        f"retraining {model_cls_name} on 100% of data ({len(df):,} rows x {x.shape[1]} features)"
    )
    fresh.fit(x, y)
    progress(f"{model_cls_name} final training complete")

    await ledger.put("final_model", fresh)
    # Sentinel flag consumed by calc_metrics: final_model was trained on
    # every row, including anything in test_data. Scoring it on
    # test_data is a trivial 1.0 that misleads both reviewers and the
    # leak detector. The flag lets calc_metrics refuse the nonsensical
    # comparison upfront.
    await ledger.put("_final_model_trained_on_all_rows", True)

    return ToolResult(
        message=f"Retrained {model_cls_name} on 100% of data ({len(df)} rows). Stored as 'final_model'.",
    )


# ---------------------------------------------------------------------------
# Hill-climbing ensemble
# ---------------------------------------------------------------------------


def _resolve_oof_name(ref: str, available: list[str]) -> str | None:
    """Map a user-supplied model reference to an OOF manifest key.

    Accepts manifest keys directly (``fit_lightgbm``), ledger-style
    keys (``model_lightgbm`` → ``fit_lightgbm``), or prior-run keys
    (``<run>/fit_lightgbm``).  Returns ``None`` when no match is found.
    """
    if ref in available:
        return ref
    if ref.startswith("model_"):
        candidate = "fit_" + ref[len("model_") :]
        if candidate in available:
            return candidate
    for name in available:
        if name.endswith(f"/{ref}") or name.endswith(f"/fit_{ref}"):
            return name
    return None


def _resolve_oof_names(ref: str, available: list[str]) -> list[str]:
    """Expand a user-supplied model reference to one or more manifest keys.

    A bare name like ``fit_lightgbm`` expands to all iteration-qualified
    entries (``fit_lightgbm_iter1``, ``fit_lightgbm_iter2``, …).  A fully
    qualified name like ``fit_lightgbm_iter2`` resolves to exactly that.
    Falls back to :func:`_resolve_oof_name` for prior-run and alias keys.
    """
    exact = _resolve_oof_name(ref, available)
    if exact is not None:
        return [exact]

    # Expand bare name to all iteration-qualified entries.
    prefix = ref + "_iter"
    matches = sorted(n for n in available if n.startswith(prefix))
    if matches:
        return matches

    # Try model_ -> fit_ alias then expand.
    if ref.startswith("model_"):
        bare = "fit_" + ref[len("model_") :]
        prefix2 = bare + "_iter"
        matches2 = sorted(n for n in available if n.startswith(prefix2))
        if matches2:
            return matches2

    return []


async def hill_climb_ensemble(
    ledger: Ledger,
    params: HillClimbEnsembleParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Greedy hill-climbing ensemble over OOF predictions on the holdout."""
    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
    )

    progress = progress_cb or _noop_progress

    try:
        manifest: dict[str, Any] = await ledger.get("_oof_manifest")
    except KeyError:
        return ToolResult(
            message="Error: no OOF predictions found. Fit at least 2 models first.",
        )

    available = list(manifest.get("models", {}).keys())

    resolved_names: list[str] = []
    unresolved: list[str] = []
    for ref in params.models:
        matches = _resolve_oof_names(ref, available)
        if not matches:
            unresolved.append(ref)
        else:
            resolved_names.extend(matches)
    if unresolved:
        return ToolResult(
            message=(
                f"Error: OOF predictions not found for {unresolved}. "
                f"Available: {available}. Use names from diversity_report "
                f"(e.g. 'fit_lightgbm') or ledger keys (e.g. 'model_lightgbm')."
            ),
        )
    if len(resolved_names) < 2:
        return ToolResult(
            message=(
                f"Error: hill_climb_ensemble requires at least 2 models with "
                f"OOF predictions. Resolved: {resolved_names}"
            ),
        )

    ref_entry = manifest["models"][resolved_names[0]]
    ref_hash = ref_entry.get("row_id_hash")
    ref_n = ref_entry.get("n_rows")
    aligned = [resolved_names[0]]
    for name in resolved_names[1:]:
        e = manifest["models"][name]
        if e.get("n_rows") != ref_n or e.get("row_id_hash") != ref_hash:
            logger.warning(
                "hill_climb_ensemble: skipping %s (row_id_hash mismatch with %s)",
                name,
                resolved_names[0],
            )
            continue
        aligned.append(name)
    resolved_names = aligned
    if len(resolved_names) < 2:
        return ToolResult(
            message=(
                "Error: after filtering for row alignment, fewer than 2 "
                f"models remain. Resolved: {resolved_names}"
            ),
        )

    cls_flags = [manifest["models"][n].get("has_proba", False) for n in resolved_names]
    cls = all(cls_flags)

    model_names: list[str] = []
    probas: list[np.ndarray | None] = []
    preds: list[np.ndarray] = []
    pred_arrays: list[np.ndarray | None] = []
    y_test = None
    for name in resolved_names:
        oof_data = await ledger.get(f"_oof_{name}")
        if y_test is None:
            y_test = oof_data["y_test"]
        model_names.append(name)

        if cls and "y_proba" in oof_data:
            proba = oof_data["y_proba"]
            probas.append(proba)
            preds.append(np.argmax(proba, axis=1) if proba.ndim == 2 else (proba > 0.5).astype(int))
        else:
            probas.append(None)
            preds.append(oof_data["y_pred"])

        if "pred_proba" in oof_data:
            pred_arrays.append(oof_data["pred_proba"])
        elif "pred_pred" in oof_data:
            pred_arrays.append(oof_data["pred_pred"])
        else:
            pred_arrays.append(None)

    configured_metric = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured_metric, is_classification=cls)

    progress(f"hill-climbing over {len(model_names)} models on {len(y_test):,} holdout rows")  # type: ignore[arg-type]  # y_test is set before this point (checked above)

    def _score_blend(indices: list[int]) -> float:
        if cls and all(probas[i] is not None for i in indices):
            avg_proba = np.mean([probas[i] for i in indices], axis=0)
            avg_pred = (
                np.argmax(avg_proba, axis=1)
                if avg_proba.ndim == 2
                else (avg_proba > 0.5).astype(int)
            )
            computed = compute_report_metrics(
                [metric_name],
                y_test,
                avg_pred,
                is_classification=True,
                y_proba=avg_proba,
            )
        else:
            avg_pred = np.mean([preds[i] for i in indices], axis=0)
            computed = compute_report_metrics(
                [metric_name],
                y_test,
                avg_pred,
                is_classification=cls,
            )
        return float(computed.get(metric_name, 0.0))

    from governor_ds_tools.tools._helpers import _metric_is_lower_better

    lower_better = _metric_is_lower_better(metric_name)

    selected: list[int] = []
    if lower_better:
        best_idx = min(range(len(model_names)), key=lambda i: _score_blend([i]))
    else:
        best_idx = max(range(len(model_names)), key=lambda i: _score_blend([i]))
    selected.append(best_idx)
    best_score = _score_blend(selected)
    progress(f"seed: {model_names[best_idx]} ({metric_name}={best_score:.4f})")

    for step in range(params.max_models - 1):
        candidates = []
        for i in range(len(model_names)):
            trial = [*selected, i]
            s = _score_blend(trial)
            candidates.append((s, i))
        candidates.sort(reverse=not lower_better)
        top_score, top_idx = candidates[0]

        improvement = best_score - top_score if lower_better else top_score - best_score

        if improvement < params.min_improvement:
            progress(
                f"stopped at step {step + 1}: improvement {improvement:.6f} < {params.min_improvement}"
            )
            break
        selected.append(top_idx)
        best_score = top_score
        progress(f"step {step + 2}: +{model_names[top_idx]} → {metric_name}={best_score:.4f}")

    selection_counts: dict[str, int] = {}
    for i in selected:
        name = model_names[i]
        selection_counts[name] = selection_counts.get(name, 0) + 1

    if cls and all(probas[i] is not None for i in selected):
        final_proba = np.mean([probas[i] for i in selected], axis=0)
        final_pred = (
            np.argmax(final_proba, axis=1)
            if final_proba.ndim == 2
            else (final_proba > 0.5).astype(int)
        )
    else:
        final_pred = np.mean([preds[i] for i in selected], axis=0)
        final_proba = None

    # Persist the ensemble's own holdout output so rank_average_ensembles
    # can combine ensemble-level results (pairs with 'hill_climb_pred').
    if final_proba is not None:
        await ledger.put(
            "hill_climb_oof",
            {"y_test": y_test, "y_proba": final_proba},
        )
    else:
        await ledger.put(
            "hill_climb_oof",
            {"y_test": y_test, "y_pred": final_pred},
        )

    weights = {model_names[i]: selected.count(i) / len(selected) for i in set(selected)}
    bundle = {
        "hill_climb_weights": weights,
        "hill_climb_selected": [model_names[i] for i in selected],
        "is_classification": cls,
        "n_classes": int(np.unique(y_test).size) if cls else None,  # type: ignore[arg-type]  # y_test is set before this point (checked above)
    }
    await ledger.put("model", bundle)
    await ledger.put("hill_climb_ensemble", bundle)

    # Blend predictions on unlabeled test set if all selected models have them.
    selected_unique = list(set(selected))
    if all(pred_arrays[i] is not None for i in selected_unique):
        blended_pred = np.mean([pred_arrays[i] for i in selected], axis=0)
        await ledger.put("hill_climb_pred", blended_pred)

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        bundle,
        best_score,
        metric_name,
        all_metrics={metric_name: best_score},
        feature_columns=[],
        target_col=params.target_col,
        fit_tool="hill_climb_ensemble",
        fit_params={"selection": selection_counts},
    )
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=best_score,
    )
    sel_str = ", ".join(f"{k}×{v}" for k, v in selection_counts.items())
    pred_note = ""
    if all(pred_arrays[i] is not None for i in selected_unique):
        n_pred = len(pred_arrays[selected_unique[0]])  # type: ignore[arg-type]  # selected models all have predictions
        pred_note = (
            f" Blended predictions on {n_pred:,} unlabeled rows stored as 'hill_climb_pred'."
        )
    return ToolResult(
        message=(
            f"Hill-climbing ensemble: {len(selected)} selections from "
            f"{len(model_names)} models → {metric_name}={best_score:.4f}. "
            f"Selection: [{sel_str}]. Stored as 'model' and "
            f"'hill_climb_ensemble'.{pred_note}{best_note}"
        ),
        metrics={metric_name: round(best_score, 6)},
    )


# ---------------------------------------------------------------------------
# Logit stacking (cross-model meta-learner over OOF predictions)
# ---------------------------------------------------------------------------


def _load_pred_array(
    oofs_dir: Path,
    slug: str,
    is_cls: bool,
) -> np.ndarray | None:
    """Load a prediction-data array (pred_proba or pred_pred) from disk."""
    if is_cls:
        pred_proba_path = oofs_dir / f"{slug}_pred_proba.npy"
        if pred_proba_path.exists():
            try:
                proba = np.load(pred_proba_path)
                logits = np.clip(np.log(proba / (1 - proba + 1e-15)), -30, 30)
                if logits.ndim == 2 and logits.shape[1] == 2:
                    return logits[:, 1:2]  # type: ignore[no-any-return]  # loaded arrays are untyped
                return logits  # type: ignore[no-any-return]  # loaded arrays are untyped
            except Exception:
                logger.debug(
                    "failed to load %s; falling back to pred_pred",
                    pred_proba_path,
                    exc_info=True,
                )

    pred_pred_path = oofs_dir / f"{slug}_pred_pred.npy"
    if pred_pred_path.exists():
        try:
            return np.load(pred_pred_path).reshape(-1, 1)  # type: ignore[no-any-return]  # loaded arrays are untyped
        except Exception:
            logger.debug(
                "failed to load %s",
                pred_pred_path,
                exc_info=True,
            )
    return None


def _load_prior_run_oofs(
    ref_n_rows: int,
    ref_hash: str,
    is_cls: bool,
    current_names: list[str],
    progress: Callable[[str], None],
    *,
    ref_pred_n_rows: int | None = None,
    ref_pred_hash: str | None = None,
    exclude_dir: str | None = None,
) -> tuple[
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
]:
    """Scan ``results/*/oofs/`` for OOF arrays from prior runs.

    Returns three lists of ``(name, array)`` tuples:

    1. **oof_pairs**, models whose OOF ``row_id_hash`` matches the
       current run.  These participate in meta-learner fitting.
    2. **pred_pairs**, the corresponding pred arrays for oof_pairs
       models (test-set predictions).
    3. **pred_only_pairs**, models whose OOF hash does *not* match
       (different train/test split) but whose pred arrays are aligned
       to the current run's prediction data.  These cannot participate
       in meta-learner fitting but contribute to the blended submission.

    Models already present in ``current_names`` are skipped.
    ``exclude_dir`` (the current run's results directory) is skipped
    entirely, its incrementally persisted OOFs are the in-ledger models
    again, and re-loading them double-counts every current model.
    """
    import json as _json
    from pathlib import Path

    # Earlier runs' results directories are the current one's siblings: on
    # the run store, results/<run> (mounted read-only for earlier runs, 1.9).
    # GOVERNOR's results/ under the working directory is the fallback.
    results_dir = Path(exclude_dir).parent if exclude_dir else Path("results")
    if not results_dir.is_dir():
        return [], [], []

    excluded = Path(exclude_dir).resolve() if exclude_dir else None

    oof_pairs: list[tuple[str, np.ndarray]] = []
    pred_pairs: list[tuple[str, np.ndarray]] = []
    pred_only_pairs: list[tuple[str, np.ndarray]] = []

    for run_dir in sorted(results_dir.iterdir()):
        if excluded is not None and run_dir.resolve() == excluded:
            continue
        manifest_path = run_dir / "oofs" / "manifest.json"
        if not manifest_path.exists():
            continue

        try:
            run_manifest = _json.loads(manifest_path.read_text())
        except Exception:
            logger.debug(
                "skipping unreadable prior-run manifest %s",
                manifest_path,
                exc_info=True,
            )
            continue

        for model_name, entry in run_manifest.get("models", {}).items():
            prior_key = f"{run_dir.name}/{model_name}"
            if prior_key in current_names:
                continue

            slug = model_name.replace(" ", "_")
            oofs_dir = run_dir / "oofs"

            oof_hash_matches = (
                entry.get("n_rows") == ref_n_rows and entry.get("row_id_hash") == ref_hash
            )

            if oof_hash_matches:
                # Full match, load OOF array for meta-learner fitting
                oof_arr = None
                if is_cls:
                    proba_path = oofs_dir / f"{slug}_y_proba.npy"
                    if proba_path.exists():
                        try:
                            proba = np.load(proba_path)
                            logits = np.clip(
                                np.log(proba / (1 - proba + 1e-15)),
                                -30,
                                30,
                            )
                            if logits.ndim == 2 and logits.shape[1] == 2:
                                oof_arr = logits[:, 1:2]
                            else:
                                oof_arr = logits
                        except Exception:
                            logger.debug(
                                "skipping unreadable prior OOF %s",
                                proba_path,
                                exc_info=True,
                            )
                            continue

                if oof_arr is None:
                    pred_path = oofs_dir / f"{slug}_y_pred.npy"
                    if pred_path.exists():
                        try:
                            oof_arr = np.load(pred_path).reshape(-1, 1)
                        except Exception:
                            logger.debug(
                                "skipping unreadable prior OOF %s",
                                pred_path,
                                exc_info=True,
                            )
                            continue

                if oof_arr is None:
                    continue

                oof_pairs.append((prior_key, oof_arr))

                pred_arr = _load_pred_array(oofs_dir, slug, is_cls)
                if pred_arr is not None:
                    pred_pairs.append((prior_key, pred_arr))
            else:
                # OOF hash mismatch, check if pred arrays are aligned
                if ref_pred_n_rows is None or ref_pred_hash is None:
                    continue
                pred_n = entry.get("n_pred_rows")
                pred_h = entry.get("pred_row_id_hash")
                if pred_n != ref_pred_n_rows or pred_h != ref_pred_hash:
                    continue

                pred_arr = _load_pred_array(oofs_dir, slug, is_cls)
                if pred_arr is not None:
                    pred_only_pairs.append((prior_key, pred_arr))

    return oof_pairs, pred_pairs, pred_only_pairs


async def logit_stack(
    ledger: Ledger,
    params: LogitStackParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Build a meta-learner over OOF predictions from all (or selected) models."""
    from sklearn.linear_model import LogisticRegression, Ridge

    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
    )

    progress = progress_cb or _noop_progress

    try:
        manifest: dict[str, Any] = await ledger.get("_oof_manifest")
    except KeyError:
        return ToolResult(
            message="Error: no OOF predictions found. Fit at least 2 models first.",
        )

    available = list(manifest.get("models", {}).keys())
    if params.models:
        selected: list[str] = []
        missing: list[str] = []
        for ref in params.models:
            matches = _resolve_oof_names(ref, available)
            if not matches:
                missing.append(ref)
            else:
                selected.extend(matches)
        if missing:
            return ToolResult(
                message=f"Error: OOF predictions not found for {missing}. Available: {available}",
            )
    else:
        selected = available

    if len(selected) < 2:
        return ToolResult(
            message=f"Error: logit_stack requires at least 2 models with OOF predictions. Available: {available}",
        )

    ref_entry = manifest["models"][selected[0]]
    ref_n_rows = ref_entry["n_rows"]
    ref_hash = ref_entry["row_id_hash"]

    for name in selected[1:]:
        entry = manifest["models"][name]
        if entry["n_rows"] != ref_n_rows or entry["row_id_hash"] != ref_hash:
            return ToolResult(
                message=(
                    f"Error: row alignment mismatch between '{selected[0]}' and "
                    f"'{name}'. n_rows: {ref_n_rows} vs {entry['n_rows']}, "
                    f"row_id_hash match: {ref_hash == entry['row_id_hash']}. "
                    f"All OOF arrays must cover the same rows in the same order."
                ),
            )

    cls_flags = [manifest["models"][n].get("has_proba", False) for n in selected]
    is_cls = all(cls_flags)

    progress(f"building logit stack over {len(selected)} models: {selected}")

    meta_features = []
    y_true = None
    for name in selected:
        oof_data = await ledger.get(f"_oof_{name}")
        if y_true is None:
            y_true = oof_data["y_test"]

        if is_cls and "y_proba" in oof_data:
            proba = oof_data["y_proba"]
            logits = np.clip(np.log(proba / (1 - proba + 1e-15)), -30, 30)
            if logits.ndim == 2 and logits.shape[1] == 2:
                meta_features.append(logits[:, 1:2])
            else:
                meta_features.append(logits)
        else:
            pred = oof_data["y_pred"]
            meta_features.append(pred.reshape(-1, 1))

    # --- Cross-run OOF loading ---
    prior_selected: list[str] = []
    prior_pred_features: list[np.ndarray] = []
    pred_only_names: list[str] = []
    pred_only_features: list[np.ndarray] = []
    if params.load_prior_oofs:
        # Determine pred-alignment reference from the current run's manifest
        # so _load_prior_run_oofs can match pred-only models.
        _first_current = selected[0]
        _first_entry = manifest["models"][_first_current]
        _rp_n = _first_entry.get("n_pred_rows")
        _rp_h = _first_entry.get("pred_row_id_hash")

        try:
            _own_results_dir = await ledger.get("_config_results_dir")
        except KeyError:
            _own_results_dir = None

        prior_loaded, prior_pred_loaded, prior_pred_only = _load_prior_run_oofs(
            ref_n_rows,
            ref_hash,
            is_cls,
            selected,
            progress,
            ref_pred_n_rows=_rp_n,
            ref_pred_hash=_rp_h,
            exclude_dir=_own_results_dir,
        )
        for prior_name, arr in prior_loaded:
            meta_features.append(arr)
            prior_selected.append(prior_name)
        prior_pred_features = [arr for _, arr in prior_pred_loaded]
        for pname, parr in prior_pred_only:
            pred_only_names.append(pname)
            pred_only_features.append(parr)
        if prior_selected:
            progress(f"loaded {len(prior_selected)} OOF arrays from prior runs")
            selected = list(selected) + prior_selected
        if pred_only_names:
            progress(
                f"loaded {len(pred_only_names)} pred-only arrays from prior "
                f"runs (OOF hash mismatch, pred arrays aligned)"
            )

    x_meta = np.hstack(meta_features)
    progress(f"meta-feature matrix: {x_meta.shape}")

    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification=is_cls)

    if is_cls:
        meta_model = LogisticRegression(C=params.C, penalty="l2", max_iter=1000)
    else:
        meta_model = Ridge(alpha=1.0 / params.C)

    from sklearn.model_selection import cross_val_predict

    if is_cls:
        oof_meta_proba = cross_val_predict(
            meta_model,
            x_meta,
            y_true,
            cv=5,
            method="predict_proba",
        )
        oof_meta_pred = np.argmax(oof_meta_proba, axis=1)
        computed = compute_report_metrics(
            [metric_name],
            y_true,
            oof_meta_pred,
            is_classification=True,
            y_proba=oof_meta_proba,
        )
    else:
        oof_meta_pred = cross_val_predict(meta_model, x_meta, y_true, cv=5)
        computed = compute_report_metrics(
            [metric_name],
            y_true,
            oof_meta_pred,
            is_classification=False,
        )
    oof_score = float(computed.get(metric_name, 0.0))

    # Persist the stack's own OOF so rank_average_ensembles can combine
    # ensemble-level outputs (pairs with 'logit_stack_pred' below).
    if is_cls:
        await ledger.put(
            "logit_stack_oof",
            {"y_test": y_true, "y_proba": oof_meta_proba},
        )
    else:
        await ledger.put(
            "logit_stack_oof",
            {"y_test": y_true, "y_pred": oof_meta_pred},
        )

    meta_model.fit(x_meta, y_true)

    # --- Prediction-data blending (unlabeled competition test set) ---
    # Current-run models: read pred arrays from the ledger manifest.
    # Prior-run models: already loaded by _load_prior_run_oofs above.
    pred_note = ""
    current_models = [n for n in selected if n not in prior_selected]
    ref_pred_n = (
        manifest["models"][current_models[0]].get("n_pred_rows") if current_models else None
    )
    current_has_pred = ref_pred_n is not None and all(
        manifest["models"][n].get("n_pred_rows") is not None for n in current_models
    )
    if current_has_pred:
        ref_pred_hash = manifest["models"][current_models[0]].get("pred_row_id_hash")
        pred_aligned = all(
            manifest["models"][n].get("n_pred_rows") == ref_pred_n
            and manifest["models"][n].get("pred_row_id_hash") == ref_pred_hash
            for n in current_models[1:]
        )
        if pred_aligned:
            pred_meta_features = []
            for name in current_models:
                oof_data = await ledger.get(f"_oof_{name}")
                if is_cls and "pred_proba" in oof_data:
                    proba = oof_data["pred_proba"]
                    logits = np.clip(
                        np.log(proba / (1 - proba + 1e-15)),
                        -30,
                        30,
                    )
                    if logits.ndim == 2 and logits.shape[1] == 2:
                        pred_meta_features.append(logits[:, 1:2])
                    else:
                        pred_meta_features.append(logits)
                else:
                    pred = oof_data["pred_pred"]
                    pred_meta_features.append(pred.reshape(-1, 1))

            # Append prior-run pred arrays if available and aligned
            prior_pred_ok = len(prior_pred_features) == len(prior_selected) and all(
                arr.shape[0] == ref_pred_n for arr in prior_pred_features
            )
            if prior_pred_ok:
                pred_meta_features.extend(prior_pred_features)

            expected_cols = len(current_models) + (len(prior_selected) if prior_pred_ok else 0)
            if len(pred_meta_features) == expected_cols:
                x_pred_meta = np.hstack(pred_meta_features)
                if is_cls:
                    pred_blended = meta_model.predict_proba(x_pred_meta)
                else:
                    pred_blended = meta_model.predict(x_pred_meta)

                # Blend in pred-only models (different OOF split, same
                # test-set rows).  The meta-learner has no learned
                # weights for these, so average its output with the
                # pred-only logits in logit-space, weighting the
                # meta-learner proportionally to its model count.
                n_meta_models = expected_cols
                if pred_only_features:
                    aligned = [
                        (n, a)
                        for n, a in zip(
                            pred_only_names,
                            pred_only_features,
                            strict=True,
                        )
                        if a.shape[0] == ref_pred_n
                    ]
                    if aligned:
                        aligned_names = [n for n, _ in aligned]
                        aligned_arrs = [a for _, a in aligned]

                        if is_cls and pred_blended.ndim == 2 and pred_blended.shape[1] == 2:
                            meta_logits = np.clip(
                                np.log(pred_blended[:, 1:2] / (pred_blended[:, 0:1] + 1e-15)),
                                -30,
                                30,
                            )
                        elif is_cls and pred_blended.ndim == 2:
                            meta_logits = np.clip(
                                np.log(pred_blended / (1 - pred_blended + 1e-15)),
                                -30,
                                30,
                            )
                        else:
                            meta_logits = pred_blended.reshape(-1, 1)

                        n_extra = len(aligned_arrs)
                        total = n_meta_models + n_extra
                        blended_logits = (
                            meta_logits * n_meta_models + np.sum(aligned_arrs, axis=0)
                        ) / total

                        if is_cls:
                            from scipy.special import expit

                            blended_proba = expit(blended_logits)
                            if pred_blended.ndim == 2 and pred_blended.shape[1] == 2:
                                pred_blended = np.hstack([1 - blended_proba, blended_proba])
                            else:
                                pred_blended = blended_proba
                        else:
                            pred_blended = blended_logits

                        pred_note = (
                            f" Blended predictions on {ref_pred_n} unlabeled"
                            f" rows ({n_meta_models} meta-learner models + "
                            f"{n_extra} pred-only models) "
                            f"stored as 'logit_stack_pred'."
                        )
                        progress(
                            f"blended prediction_data: {n_meta_models} "
                            f"meta-learner + {n_extra} "
                            f"pred-only → logit_stack_pred"
                        )
                        selected = list(selected) + aligned_names

                if not pred_note:
                    pred_note = (
                        f" Blended predictions on {ref_pred_n} unlabeled rows "
                        f"stored as 'logit_stack_pred'."
                    )
                    progress(f"blended prediction_data: {x_pred_meta.shape} → logit_stack_pred")

                await ledger.put("logit_stack_pred", pred_blended)
            else:
                pred_note = (
                    " WARNING: prior-run prediction_data arrays could not "
                    "be aligned, skipping submission blend."
                )
        else:
            pred_note = (
                " WARNING: prediction_data arrays have mismatched row "
                "counts or hashes across models, skipping submission blend."
            )

    if not pred_note and pred_only_names:
        pred_note = (
            f" WARNING: {len(pred_only_names)} pred-only models loaded "
            f"but no current-run prediction data available, "
            f"pred-only models could not be blended."
        )

    bundle = {
        "logit_stack_meta": meta_model,
        "logit_stack_base_models": selected,
        "is_classification": is_cls,
    }
    await ledger.put("model", bundle)
    await ledger.put("logit_stack", bundle)

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        bundle,
        oof_score,
        metric_name,
        all_metrics={metric_name: oof_score},
        feature_columns=None,
        target_col=params.target_col,
        fit_tool="logit_stack",
        fit_params={"C": params.C, "base_models": selected},
    )
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=oof_score,
    )
    return ToolResult(
        message=(
            f"Logit stack over {len(selected)} models: {selected}. "
            f"OOF {metric_name}={oof_score:.4f}. "
            f"Stored as 'model' and 'logit_stack'.{best_note}{pred_note}"
        ),
        metrics={metric_name: round(oof_score, 6)},
    )


# ---------------------------------------------------------------------------
# Diversity report (pairwise Spearman correlation of OOF predictions)
# ---------------------------------------------------------------------------


async def diversity_report(
    ledger: Ledger,
    params: DiversityReportParams,
) -> ToolResult:
    """Compute pairwise Spearman correlation between OOF predictions."""
    from scipy.stats import spearmanr

    try:
        manifest: dict[str, Any] = await ledger.get("_oof_manifest")
    except KeyError:
        return ToolResult(
            message="Error: no OOF predictions found. Fit at least 2 models first.",
        )

    available = list(manifest.get("models", {}).keys())
    if params.models:
        selected: list[str] = []
        missing: list[str] = []
        for ref in params.models:
            matches = _resolve_oof_names(ref, available)
            if not matches:
                missing.append(ref)
            else:
                selected.extend(matches)
        if missing:
            return ToolResult(
                message=f"Error: OOF predictions not found for {missing}. Available: {available}",
            )
    else:
        selected = available

    if len(selected) >= 2:
        ref_entry = manifest["models"][selected[0]]
        ref_hash = ref_entry.get("row_id_hash")
        ref_n = ref_entry.get("n_rows")
        aligned = [selected[0]]
        for name in selected[1:]:
            e = manifest["models"][name]
            if e.get("n_rows") != ref_n or e.get("row_id_hash") != ref_hash:
                logger.warning(
                    "diversity_report: skipping %s (row_id_hash mismatch with %s)",
                    name,
                    selected[0],
                )
                continue
            aligned.append(name)
        selected = aligned

    if len(selected) < 2:
        return ToolResult(
            message=f"Error: need at least 2 models. Available: {available}",
        )

    preds: dict[str, np.ndarray] = {}
    y_true = None
    for name in selected:
        oof_data = await ledger.get(f"_oof_{name}")
        if y_true is None:
            y_true = oof_data["y_test"]
        if "y_proba" in oof_data:
            proba = oof_data["y_proba"]
            preds[name] = proba[:, -1] if proba.ndim == 2 else proba
        else:
            preds[name] = oof_data["y_pred"]

    names = list(preds.keys())
    n = len(names)
    corr_matrix = np.ones((n, n))
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            rho, _ = spearmanr(preds[names[i]], preds[names[j]])
            corr_matrix[i, j] = rho
            corr_matrix[j, i] = rho
            pairs.append((names[i], names[j], round(float(rho), 4)))

    pairs.sort(key=lambda x: x[2])
    mean_corr = float(np.mean([p[2] for p in pairs]))

    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
    )

    configured = await _get_target_metric(ledger)
    is_cls = manifest["models"][selected[0]].get("has_proba", False)
    metric_name = _resolve_winning_metric(configured, is_classification=is_cls)

    loo_contributions: dict[str, float] = {}
    if len(selected) >= 3:
        all_pred_arrays = [preds[n] for n in selected]
        full_avg = np.mean(all_pred_arrays, axis=0)
        full_pred = (full_avg > 0.5).astype(int) if is_cls else full_avg
        full_computed = compute_report_metrics(
            [metric_name],
            y_true,
            full_pred,
            is_classification=is_cls,
            y_proba=full_avg if is_cls else None,
        )
        full_score = float(full_computed.get(metric_name, 0.0))

        for idx, name in enumerate(selected):
            leave_out = [p for k, p in enumerate(all_pred_arrays) if k != idx]
            loo_avg = np.mean(leave_out, axis=0)
            loo_pred = (loo_avg > 0.5).astype(int) if is_cls else loo_avg
            loo_computed = compute_report_metrics(
                [metric_name],
                y_true,
                loo_pred,
                is_classification=is_cls,
                y_proba=loo_avg if is_cls else None,
            )
            loo_score = float(loo_computed.get(metric_name, 0.0))
            loo_contributions[name] = round(full_score - loo_score, 6)

    lines = [
        f"Diversity report over {len(selected)} models:",
        f"  Mean pairwise Spearman ρ: {mean_corr:.4f}",  # noqa: RUF001
        "",
        "  Pairwise correlations (ascending):",
    ]
    for a, b, rho in pairs:
        lines.append(f"    {a} ↔ {b}: ρ={rho:.4f}")  # noqa: RUF001
    lines.append(f"\n  Most diverse pair: {pairs[0][0]} ↔ {pairs[0][1]} (ρ={pairs[0][2]:.4f})")  # noqa: RUF001
    lines.append(f"  Most redundant pair: {pairs[-1][0]} ↔ {pairs[-1][1]} (ρ={pairs[-1][2]:.4f})")  # noqa: RUF001

    if loo_contributions:
        lines.append(f"\n  Leave-one-out Δ{metric_name} (positive = model helps):")
        for name, delta in sorted(loo_contributions.items(), key=lambda x: -x[1]):
            lines.append(f"    {name}: {delta:+.6f}")

    report = "\n".join(lines)
    await ledger.put("_diversity_report", report)
    return ToolResult(message=report)


# ---------------------------------------------------------------------------
# Optuna Bayesian hyperparameter search
# ---------------------------------------------------------------------------

# Default search spaces per model type.  Each value is a callable that
# takes an optuna.trial.Trial and returns a dict of suggested params.


def _xgb_search_space(trial: Any, cls: bool) -> dict[str, Any]:
    """Define XGBoost hyperparameter search space."""
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
        "random_state": 42,
    }
    if cls:
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 0.5, 3.0)
    return params


def _lgbm_search_space(trial: Any, cls: bool) -> dict[str, Any]:
    """Define LightGBM hyperparameter search space."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 2000),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "random_state": 42,
        "verbose": -1,
    }


def _catboost_search_space(trial: Any, cls: bool) -> dict[str, Any]:
    """Define CatBoost hyperparameter search space."""
    return {
        "iterations": trial.suggest_int("iterations", 100, 2000),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "bootstrap_type": "Bernoulli",
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
        "random_seed": 42,
        "verbose": 0,
    }


def _histgb_search_space(trial: Any, cls: bool) -> dict[str, Any]:
    """Define HistGradientBoosting hyperparameter search space."""
    return {
        "max_iter": trial.suggest_int("max_iter", 100, 2000),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        "random_state": 42,
    }


_SEARCH_SPACES: dict[str, Any] = {
    "xgboost": _xgb_search_space,
    "lightgbm": _lgbm_search_space,
    "catboost": _catboost_search_space,
    "histgb": _histgb_search_space,
}

# Overrides that should never be set in optuna_search. These are native-library
# optimization-target parameters (loss function, internal eval metric) that
# affect training but not Optuna's trial selection, that's controlled by the
# ``scoring`` argument to ``cross_val_score``. Passing them is almost always
# an agent confusing sklearn scorer names with library-native metric names,
# and produces incompatible multiclass/binary combinations.
_OPTUNA_FORBIDDEN_OVERRIDES: dict[str, set[str]] = {
    "xgboost": {"eval_metric", "objective"},
    "lightgbm": {"metric", "objective"},
    "catboost": {"eval_metric", "loss_function"},
}


def _find_unknown_override_keys(
    model_cls: type,
    overrides: dict[str, Any],
) -> list[str]:
    """Return override keys that the model class cannot accept.

    Only validates classes with a closed __init__ signature (no **kwargs).
    For **kwargs-accepting classes (XGBoost, LightGBM) unknown keys are
    silently swallowed and can't trigger TypeError, so we skip validation
    rather than maintain a library-specific allowlist.
    """
    import inspect

    sig = inspect.signature(model_cls)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_kwargs:
        return []
    known = {
        name
        for name, p in sig.parameters.items()
        if name != "self" and p.kind != inspect.Parameter.VAR_POSITIONAL
    }
    return sorted(k for k in overrides if k not in known)


def _build_model_classes() -> dict[str, dict[str, type]]:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
    )

    return {
        "xgboost": {"classification": XGBClassifier, "regression": XGBRegressor},
        "lightgbm": {"classification": LGBMClassifier, "regression": LGBMRegressor},
        "catboost": {"classification": CatBoostClassifier, "regression": CatBoostRegressor},
        "histgb": {
            "classification": HistGradientBoostingClassifier,
            "regression": HistGradientBoostingRegressor,
        },
    }


_MODEL_CLASSES: dict[str, dict[str, type]] = _build_model_classes()

# Default wall-clock cap on a single optuna_search study. The
# 2026-05-26-14-37-01 F1 run burned 7,266s (2 hours) on one 60-trial
# LightGBM search that never improved on the baseline, most of those
# trials were marginal-cost noise past the ~10-trial mark. The cap
# started at 600s, but every optuna_search in the 2026-06-11 s6e5 run
# (350k rows) timed out mid-search at 600s with only a handful of
# completed trials, so the search never converged at all. 1800s keeps
# a bad search from eating a multi-hour block while giving 300k+-row
# studies room to finish 20-30 trials. Callers can still set
# ``OptunaSearchParams.timeout_seconds`` explicitly in either
# direction.
_DEFAULT_OPTUNA_TIMEOUT_S = 1800


async def optuna_search(
    ledger: Ledger,
    params: OptunaSearchParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Run Bayesian hyperparameter optimization using Optuna."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    from governor_ds_tools.tools._helpers import (
        reject_if_cv_on_resampled,
    )

    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "optuna_search")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    cv_err = await reject_if_cv_on_resampled(ledger, params.dataset, "optuna_search")
    if cv_err:
        return ToolResult(message=cv_err, refusal_code=CV_ON_RESAMPLED)

    # Split first so the 20% holdout is unseen by both search and refit.
    # Scoring on that holdout via record_fit_as_best_if_better produces a
    # number directly comparable to fit_*'s test RMSE, previously the
    # CV-mean fed straight into best_model tracking, which silently mixed
    # scoring methodologies under the same "rmse" label.
    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="optuna_search",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder
    feature_cols = list(x_train.columns)
    # Detect categorical columns the same way prepare_tree_features did,
    # so xgboost's enable_categorical flag still fires when needed.
    has_cat = any(str(dtype) == "category" for dtype in x_train.dtypes)

    cls = _is_classification(y_train)
    kind = "classification" if cls else "regression"

    from governor_ds_tools.tools._helpers import (
        resolve_sklearn_scorer,
        unflip_sklearn_score,
    )

    configured_metric = await _get_target_metric(ledger)
    if configured_metric is None:
        configured_metric = "accuracy" if cls else "r2"
    # The display name stays as the workflow-level short form; sklearn
    # gets the canonical scorer (e.g. "rmse" → "neg_root_mean_squared_error").
    scoring = configured_metric
    sklearn_scorer = resolve_sklearn_scorer(configured_metric)

    n_trials = min(params.n_trials, 200)
    timeout = (
        params.timeout_seconds if params.timeout_seconds is not None else _DEFAULT_OPTUNA_TIMEOUT_S
    )
    overrides = params.param_overrides or {}
    # Reject list values, param_overrides must be scalar (fixed) values, not grids
    bad_keys = [k for k, v in overrides.items() if isinstance(v, list)]
    if bad_keys:
        return ToolResult(
            message=(
                f"Error: param_overrides values must be scalars, not lists. "
                f"Got lists for: {bad_keys}. "
                f"optuna_search automatically searches hyperparameter ranges, "
                f"param_overrides is only for fixing a parameter to a single value "
                f"(e.g. {{'random_state': 42}}). Remove list-valued overrides and retry."
            ),
        )
    # Reject early_stopping_rounds, Optuna's CV via cross_val_score fits on
    # each training fold without an eval_set, so the estimator blows up with
    # "Must have at least 1 validation dataset for early stopping." (xgboost)
    # or a silent no-op (lightgbm/catboost). If the caller wants an early-
    # stopping fit, they should run fit_* directly after optuna_search picks
    # the best hyperparameters.
    if "early_stopping_rounds" in overrides:
        return ToolResult(
            message=(
                f"Error: param_overrides may not set 'early_stopping_rounds' "
                f"for optuna_search. Optuna runs 3-fold CV via "
                f"cross_val_score, which fits each fold without building an "
                f"eval_set, {params.model_type} then raises 'Must have at "
                f"least 1 validation dataset for early stopping.' Remove "
                f"the key and let Optuna search n_estimators/iterations "
                f"directly; use early_stopping_rounds in a subsequent "
                f"fit_* call that holds out a validation split."
            ),
        )
    # Reject native-library optimization-target overrides (eval_metric,
    # objective, loss_function, …). These don't change what Optuna optimizes
    # , the ``scoring`` argument does, and they frequently clash with the
    # library's auto-inferred multiclass objective (CatBoost's
    # ``BalancedAccuracy`` is binary-only; LightGBM's ``balanced_accuracy``
    # isn't a valid native metric name). See _OPTUNA_FORBIDDEN_OVERRIDES.
    forbidden = _OPTUNA_FORBIDDEN_OVERRIDES.get(params.model_type, set())
    collided = sorted(k for k in overrides if k in forbidden)
    if collided:
        return ToolResult(
            message=(
                f"Error: param_overrides for {params.model_type} may not set "
                f"{collided}. These are library-native optimization-target "
                f"parameters, they control the model's internal loss/early-"
                f"stopping metric, not which trial Optuna picks. Optuna's "
                f"trial selection uses scoring={scoring!r} (from the "
                f"configured target metric). Common mistake: passing the "
                f"sklearn scorer name ({scoring!r}) as an eval_metric or "
                f"metric override; those expect native-library names "
                f"(CatBoost: TotalF1, LightGBM: multi_logloss, XGBoost: "
                f"mlogloss) and often conflict with the multiclass loss. "
                f"Remove these keys and retry, the default search space is "
                f"already configured to optimize {scoring!r}."
            ),
        )
    # Reject keys the model class doesn't accept. We only validate when the
    # class has a closed signature (no **kwargs), libraries that accept
    # arbitrary kwargs silently ignore bad keys, so they won't crash, and
    # enumerating their valid keys is library-specific. CatBoost has a
    # closed 119-key signature, which is why passing XGBoost-only flags
    # like ``enable_categorical`` produces TypeErrors at __init__ time.
    model_cls_for_validation = _MODEL_CLASSES[params.model_type][kind]
    unknown = _find_unknown_override_keys(model_cls_for_validation, overrides)
    if unknown:
        return ToolResult(
            message=(
                f"Error: param_overrides for {params.model_type} includes "
                f"{unknown} which {model_cls_for_validation.__name__} does "
                f"not accept. {unknown[0]!r} is likely a flag from a different "
                f"library (e.g. 'enable_categorical' is XGBoost-only, "
                f"'class_weight' is LightGBM-only, 'auto_class_weights' is "
                f"CatBoost-only). Check the target model's documentation for "
                f"the correct parameter name, or drop the override."
            ),
        )
    search_fn = _SEARCH_SPACES[params.model_type]
    model_cls = _MODEL_CLASSES[params.model_type][kind]

    from governor_ds_tools.tools._helpers import build_cv_strategy

    # Subsample x_train for faster search, best model is refit on the
    # full x_train below, then scored on the untouched x_test holdout.
    # When group-CV is active we subsample by group rather than by row
    # so the search-time folds still respect the group boundary.
    max_search_rows = 100_000
    if len(x_train) > max_search_rows:
        if split.groups_train is not None:
            # Group-aware subsample: keep whole groups so the CV splitter
            # below can still partition them. Random-pick groups until we
            # have ~max_search_rows.
            groups_search = split.groups_train
            unique_groups = pd.Series(groups_search.unique())
            shuffled = unique_groups.sample(frac=1, random_state=42).tolist()
            target_rows = max_search_rows
            kept_groups: set[Any] = set()
            running = 0
            for g in shuffled:
                running += int((groups_search == g).sum())
                kept_groups.add(g)
                if running >= target_rows:
                    break
            mask = groups_search.isin(kept_groups)
            x_search = x_train.loc[mask]
            y_search = y_train.loc[mask]
            groups_search = groups_search.loc[mask]
        elif cls:
            x_search, _, y_search, _ = train_test_split(
                x_train,
                y_train,
                train_size=max_search_rows,
                random_state=42,
                stratify=y_train,
            )
            groups_search = None
        else:
            x_search, _, y_search, _ = train_test_split(
                x_train,
                y_train,
                train_size=max_search_rows,
                random_state=42,
            )
            groups_search = None
        search_note = f" (subsampled {len(x_search):,} of {len(x_train):,} train rows)"
    else:
        x_search, y_search = x_train, y_train
        groups_search = split.groups_train
        search_note = ""

    cv_strategy, cv_groups, _cv_label = build_cv_strategy(
        n_splits=3,
        is_classification=cls,
        groups=groups_search,
    )

    progress(
        f"running Optuna search: {n_trials} trials, model={params.model_type} ({kind}), "
        f"scoring={scoring}, data={len(x_search):,} rows x {x_search.shape[1]} features{search_note}"
    )

    from sklearn.model_selection import cross_val_score as _cv_score

    # Categorical column names for CatBoost's native ordered target-stats
    # encoding (defeats target-encoding leakage on high-cardinality cats).
    cat_feature_names = categorical_column_names(x_train)

    def objective(trial: Any) -> float:
        trial_params = search_fn(trial, cls)
        trial_params.update(overrides)
        if params.model_type == "xgboost" and has_cat:
            trial_params["enable_categorical"] = True
            trial_params["tree_method"] = "hist"
        # CatBoost: pass cat_features via fit_params, not the
        # constructor. sklearn.clone(), invoked by cross_val_score
        # for each fold, refuses an estimator whose constructor got
        # cat_features. The 2026-05-23-18-33 F1 run wasted two
        # optuna_search calls (60 trials each) this way before the
        # agent gave up on CatBoost tuning.
        cv_fit_params: dict[str, Any] = {}
        if params.model_type == "catboost":
            trial_params.pop("cat_features", None)
            if cat_feature_names:
                cv_fit_params["cat_features"] = list(cat_feature_names)
        # CatBoost rejects having both random_seed and random_state
        if params.model_type == "catboost" and "random_state" in trial_params:
            trial_params.pop("random_seed", None)
        model = model_cls(**trial_params)
        # sklearn 1.4+ replaced ``fit_params`` with ``params``; cat_features
        # rides that channel so the estimator's .fit() receives it without
        # tripping clone()'s constructor-roundtrip check. ``groups`` stays
        # a top-level kwarg per the cross_val_score signature.
        scores = _cv_score(
            model,
            x_search,
            y_search,
            cv=cv_strategy,
            scoring=sklearn_scorer,
            n_jobs=1,
            groups=cv_groups,
            params=cv_fit_params or None,
        )
        return float(scores.mean())

    study = optuna.create_study(direction="maximize")
    # Pass both budgets, Optuna stops at whichever it reaches first.
    # The wall-clock cap is the load-bearing one for cost predictability;
    # the trial cap protects against the runaway case where each trial
    # is sub-second and would otherwise vastly overshoot the configured
    # n_trials in the timeout window.
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    trials_run = len(study.trials)
    timed_out = trials_run < n_trials
    # Flip back from neg_* scorer space so the reported number is the
    # natural metric (rmse, not -rmse).
    cv_score = (
        unflip_sklearn_score(sklearn_scorer, study.best_value)
        if sklearn_scorer is not None
        else float(study.best_value)
    )
    progress(f"Optuna complete, CV {scoring}: {cv_score:.4f}, params: {study.best_params}")

    # Refit the chosen config on the full training slice (x_train), not
    # the search subsample and not the full dataset, keeps the 20%
    # x_test genuinely unseen so the holdout score is comparable to
    # fit_*'s reported test metric.
    best_params = search_fn(study.best_trial, cls)
    best_params.update(overrides)
    if params.model_type == "xgboost" and has_cat:
        best_params["enable_categorical"] = True
        best_params["tree_method"] = "hist"
    _maybe_set_catboost_cat_features(
        best_params,
        params.model_type,
        cat_feature_names,
    )
    if params.model_type == "catboost" and "random_state" in best_params:
        best_params.pop("random_seed", None)

    best_model = model_cls(**best_params)
    best_model.fit(x_train, y_train)

    await ledger.put("model", best_model)
    await ledger.put(f"model_{params.model_type}", best_model)
    await ledger.put("optuna_best_params", dict(study.best_params))
    # Persist the split so downstream fit_* / evaluation tools reuse it.
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    # Score on the held-out 20% via the same helper fit_* uses so the
    # number entered into best_model tracking is methodology-comparable.
    (
        is_new_best,
        prior_best,
        prior_metric,
        holdout_score,
        metric_name,
    ) = await record_fit_as_best_if_better(
        ledger,
        model=best_model,
        x_test=x_test,
        y_test=y_test,
        is_classification=cls,
        feature_columns=feature_cols,
        target_col=params.target_col,
        fit_tool="optuna_search",
        fit_params={
            "model_type": params.model_type,
            "n_trials": n_trials,
            "best_params": dict(study.best_params),
            "model_constructor_params": extract_fit_params(best_model),
        },
    )

    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=holdout_score,
    )
    split_note = format_split_note(split)
    cv_kind = "stratified CV" if cls else "CV"
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    # If Optuna stopped on the wall-clock budget rather than completing
    # every requested trial, say so loudly. The agent should see
    # "you asked for 60, got 18 in 600s" so it can decide whether to
    # raise timeout_seconds or trust the partial search.
    if timed_out:
        timeout_note = (
            f", stopped on the {timeout}s timeout after {trials_run} of "
            f"{n_trials} trials. Raise `timeout_seconds` if you want the "
            f"full search; the partial result below is already the best "
            f"of the {trials_run} trials that ran."
        )
    else:
        timeout_note = ""
    return ToolResult(
        message=(
            f"Optuna search complete ({trials_run} trials, 3-fold {cv_kind}{search_note})"
            f"{encoded_note}{split_note}.{timeout_note} "
            f"Test {metric_name}: {holdout_score:.4f} (CV mean: {cv_score:.4f}). "
            f"Best params: {study.best_params}. "
            f"Stored as 'model' and 'model_{params.model_type}'.{best_note}"
        ),
        metrics={metric_name: round(float(holdout_score), 6)},
    )


# ---------------------------------------------------------------------------
# Stacking ensemble
# ---------------------------------------------------------------------------


def _base_oof_correlation_guard(
    oof_meta: np.ndarray,
    model_names: list[str],
    *,
    is_classification: bool,
    n_classes: int | None,
    y: Any,
    metric_name: str,
    warn_threshold: float = 0.97,
    refuse_threshold: float = 0.99,
) -> tuple[str | None, str]:
    """Spearman-correlation guard on base OOF predictions before the meta-fit.

    Redundant bases (e.g. LightGBM + XGBoost on the same features sit at
    Spearman 0.96-0.98 on this dataset) make the meta-learner assign
    near-collinear columns negative coefficients and add no diversity:
    stacking three GBDTs gives the meta negative weight on the redundant
    base. The caller runs this after the OOF CV loop (it needs the OOF
    predictions) but before the meta-fit, so it doesn't save the CV cost;
    what it saves is the meta-fit + base refit on a degenerate stack, and
    it stops the redundant stack from being stored as best_model, telling
    the agent which base to drop. See ``docs/post_s6e5_followups.md`` item C.

    Returns ``(refuse_message, warn_note)``:

    * ``refuse_message`` is non-None when any base pair correlates above
      ``refuse_threshold``, the caller should bail with that Error.
    * ``warn_note`` is a (possibly empty) human-readable string to append
      to the success message when a pair exceeds ``warn_threshold`` but
      none refuse.

    The guard only runs for binary classification and regression, where a
    single OOF score vector per base is well-defined. Multiclass (n_classes
    > 2) is skipped, a single representative vector per base isn't
    meaningful, so the guard returns ``(None, "")``.
    """
    from scipy.stats import spearmanr

    n_models = len(model_names)
    if n_models < 2:
        return None, ""

    # Extract one representative OOF score vector per base.
    if is_classification:
        if n_classes != 2:
            return None, ""
        # Positive-class probability is column 1 of each base's block.
        base_vectors = [oof_meta[:, m_idx * n_classes + 1] for m_idx in range(n_models)]
    else:
        base_vectors = [oof_meta[:, m_idx] for m_idx in range(n_models)]

    # Per-base standalone score, so the warning can name the strongest base
    # to keep when two are redundant.
    from governor_ds_tools.tools._helpers import compute_report_metrics

    base_scores: dict[str, float] = {}
    y_arr = np.asarray(y)
    for m_idx, name in enumerate(model_names):
        if is_classification:
            block = oof_meta[:, m_idx * n_classes : (m_idx + 1) * n_classes]  # type: ignore[index, operator]  # n_classes is set for a multiclass bundle
            classes = np.unique(y_arr)
            preds = classes[block.argmax(axis=1)]
            computed = compute_report_metrics(
                [metric_name],
                y,
                preds,
                is_classification=True,
                y_proba=block,
            )
        else:
            computed = compute_report_metrics(
                [metric_name],
                y,
                base_vectors[m_idx],
                is_classification=False,
            )
        base_scores[name] = float(computed.get(metric_name, 0.0))

    # Pairwise Spearman; track the worst (most redundant) pair. We compare
    # |rho| intentionally: two base models predicting the same target are
    # positively correlated in practice, but a magnitude threshold also
    # treats a (vanishingly rare) strongly anti-correlated pair as
    # redundant, which is the conservative choice for a diversity guard.
    worst_rho = 0.0
    worst_pair: tuple[str, str] | None = None
    for i in range(n_models):
        for j in range(i + 1, n_models):
            rho, _ = spearmanr(base_vectors[i], base_vectors[j])
            rho = abs(float(rho)) if rho == rho else 0.0  # NaN-safe (constant base)
            if rho > worst_rho:
                worst_rho = rho
                worst_pair = (model_names[i], model_names[j])

    if worst_pair is None or worst_rho <= warn_threshold:
        return None, ""

    a, b = worst_pair
    strongest = a if base_scores.get(a, 0.0) >= base_scores.get(b, 0.0) else b
    weakest = b if strongest == a else a
    detail = (
        f"base OOF predictions {a!r} (standalone {metric_name} "
        f"{base_scores.get(a, 0.0):.4f}) and {b!r} ({base_scores.get(b, 0.0):.4f}) "
        f"are Spearman-correlated at {worst_rho:.3f}"
    )

    if worst_rho > refuse_threshold:
        return (
            f"Error: stack_models refused, {detail}, above the "
            f"{refuse_threshold:.2f} ceiling. They are effectively the same "
            f"predictor; the meta-learner would assign one a negative "
            f"coefficient and gain no diversity. Drop {weakest!r} (keep "
            f"{strongest!r}, the stronger base) and add an architecturally "
            f"different model instead, then retry."
        ), ""

    warn_note = (
        f" WARNING: {detail} (above {warn_threshold:.2f}). Stacking these "
        f"adds little diversity, consider dropping {weakest!r} (keep "
        f"{strongest!r}) and adding an architecturally different model."
    )
    return None, warn_note


async def stack_models(
    ledger: Ledger,
    params: StackModelsParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Build a stacking ensemble: OOF predictions from base models + meta-learner."""
    from governor_ds_tools.tools._helpers import (
        reject_if_best_model_stale,
        reject_stack_if_resampled,
    )

    for model_ref in params.models:
        stale_err = await reject_if_best_model_stale(ledger, model_ref, "stack_models")
        if stale_err:
            return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    progress = progress_cb or _noop_progress

    reserved_err = reject_reserved_split_dataset(params.dataset, "stack_models")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    # Split first so OOF base-model training runs on x_train only and
    # the meta-learner can be scored on the untouched x_test holdout.
    # Previously this tool used every row for OOF and reported the
    # meta's in-sample fit, apples-to-oranges vs fit_*'s holdout rmse.
    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="stack_models",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    feature_cols = list(x_train.columns)

    models = []
    model_names = []
    for ref in params.models:
        m = await ledger.get(ref)
        models.append(m)
        model_names.append(ref)

    # Refuse bundle bases (stacking bundles or seed ensembles). The CV
    # loop below refits each base from scratch via sklearn.base.clone,
    # which doesn't apply to a dict-shaped bundle. A future enhancement
    # could special-case bundle bases (treating them as black-box
    # predictors that produce OOF meta-features without internal CV),
    # but for now the safe move is a clear early error.
    from governor_ds_tools.tools.evaluation import (
        _check_feature_schema,
        _is_seed_ensemble,
        _is_stacking_bundle,
    )

    for name, m in zip(model_names, models, strict=True):
        if _is_seed_ensemble(m) or _is_stacking_bundle(m):
            kind = "seed ensemble" if _is_seed_ensemble(m) else "stacking bundle"
            return ToolResult(
                message=(
                    f"Error: stack_models component {name!r} is a {kind} "
                    f"bundle, not a single estimator. stack_models refits "
                    f"each base inside its CV loop, that's incompatible "
                    f"with a pre-built ensemble. Use the underlying "
                    f"single-model families (e.g. 'model_lightgbm', "
                    f"'model_xgboost') as stack components, or use the "
                    f"bundle directly as the run's best_model."
                ),
            )

    # Resampled training data corrupts 5-fold OOF generation
    # (duplicates / synthetic neighbors leak across train/val fold
    # boundaries). The 2026-05-25-23:16 F1 run hit OOF/holdout gaps
    # of 4-7pp across three stack attempts because of this. Checked
    # AFTER the bundle-rejection above so a more specific
    # bundle-shape error wins precedence when both conditions apply.
    # See ``reject_stack_if_resampled`` docstring. Pass dataset+target_col
    # so the helper can verify the cached resample split is still live;
    # otherwise FE-mutated runs hit a false-positive refusal on a clean
    # fresh split.
    resample_err = await reject_stack_if_resampled(
        ledger,
        "stack_models",
        dataset_ref=params.dataset,
        target_col=params.target_col,
    )
    if resample_err:
        return ToolResult(message=resample_err, refusal_code=RESAMPLED_SPLIT)

    # Per-base schema check before the expensive CV loop. Without this
    # the 2026-05-21-13-11-53 F1 pit-stop run burned ~13 minutes of
    # CV-folding time before CatBoost raised a positional-mismatch
    # error on the held-out predict step. Surfacing the drift up front
    # turns the wasted ~13 minutes into an instant, actionable error.
    current_features = list(x_train.columns)
    for name, m in zip(model_names, models, strict=True):
        err = _check_feature_schema(m, current_features, f"stack_models[{name}]")
        if err is None:
            continue
        return ToolResult(
            message=(
                f"{err} (component model {name!r} in the stack). Refit "
                f"this base on the current dataset (a fit_* call) before "
                f"calling stack_models, or drop it from the components "
                f"list."
            ),
        )

    cls = _is_classification(y_train)

    # OOM safety valve for the OOF loop's N_models × N_folds refits.
    # Keep high enough that mid-six-figure-row datasets aren't
    # subsampled, otherwise the bases the meta is trained on diverge
    # from the bases used at inference (the post-CV refit below uses
    # x, which IS the subsample).
    max_stack_rows = 1_000_000
    full_train_rows = len(x_train)
    if full_train_rows > max_stack_rows:
        if cls:
            x, _, y, _ = train_test_split(
                x_train,
                y_train,
                train_size=max_stack_rows,
                random_state=42,
                stratify=y_train,
            )
        else:
            x, _, y, _ = train_test_split(
                x_train,
                y_train,
                train_size=max_stack_rows,
                random_state=42,
            )
        stack_note = f" (subsampled {max_stack_rows:,} of {full_train_rows:,} train rows)"
    else:
        x, y = x_train, y_train
        stack_note = ""

    # Align groups to whatever rows survived the subsample (if any).
    stack_groups: pd.Series | None = None
    if split.groups_train is not None:
        try:
            stack_groups = split.groups_train.loc[x.index]
        except KeyError:
            stack_groups = None

    from governor_ds_tools.tools._helpers import build_cv_strategy

    cv_strategy, cv_groups, cv_label = build_cv_strategy(
        n_splits=params.cv,
        is_classification=cls,
        groups=stack_groups,
    )

    n_models = len(models)

    n_samples = len(x)
    progress(
        f"building stacking ensemble: {n_models} base models ({', '.join(model_names)}), "
        f"{cv_label}, {n_samples:,} rows{stack_note}"
    )

    if cls and hasattr(models[0], "predict_proba"):
        # For classification, use predicted probabilities as meta-features
        # First pass to discover number of classes
        n_classes = int(y.nunique())
        oof_meta = np.zeros((n_samples, n_models * n_classes), dtype=np.float64)

        for fold_idx, (train_idx, val_idx) in enumerate(
            cv_strategy.split(x, y, groups=cv_groups),
        ):
            x_tr, x_val = x.iloc[train_idx], x.iloc[val_idx]
            y_tr = y.iloc[train_idx]
            for m_idx, base in enumerate(models):
                clone = _clone_without_early_stopping(base)
                clone.fit(x_tr, y_tr)
                proba = clone.predict_proba(x_val)
                start_col = m_idx * n_classes
                oof_meta[val_idx, start_col : start_col + n_classes] = proba
            progress(f"stacking fold {fold_idx + 1}/{params.cv} complete")

        # Pre-meta correlation guard (item C). The OOF CV loop above has
        # already run (that's the expensive part, n_models * n_folds
        # refits), so this can't save CV time; what it saves is the
        # meta-fit + base-refit on a degenerate stack, and, more usefully
        # , it stops a redundant stack from being stored as best_model and
        # hands the agent an actionable drop suggestion instead of silent
        # negative meta weights.
        from governor_ds_tools.tools._helpers import (
            _resolve_winning_metric,
        )

        metric_name = _resolve_winning_metric(
            await _get_target_metric(ledger),
            is_classification=True,
        )
        refuse_msg, corr_note = _base_oof_correlation_guard(
            oof_meta,
            model_names,
            is_classification=True,
            n_classes=n_classes,
            y=y,
            metric_name=metric_name,
        )
        if refuse_msg:
            return ToolResult(message=refuse_msg)

        from sklearn.linear_model import LogisticRegressionCV

        # LogisticRegressionCV picks C from a 10-point grid via 5-fold
        # CV on log-loss instead of the default LogisticRegression(C=1.0).
        # The 2026-05-20-14:04 F1 pit-stop run's two stack attempts
        # both had OOF >> holdout gaps (0.972 vs 0.941; 0.968 vs 0.945)
        # , classic meta-learner overfit. A CV-picked C narrows that
        # gap because the meta sees the same out-of-fold signal the
        # base models did. neg_log_loss as the selection metric works
        # for binary and multiclass uniformly and is well-aligned with
        # ranking metrics like roc_auc downstream.
        meta = LogisticRegressionCV(
            Cs=10,
            cv=5,
            max_iter=1000,
            random_state=42,
            scoring="neg_log_loss",
        )
        meta.fit(oof_meta, y)
        meta_preds = meta.predict(oof_meta)
        # Probabilities feed roc_auc and any other rank-based metric.
        # Without this, an earlier 2026-05-20 F1 pit-stop run scored
        # its stack as roc_auc=0.0000, compute_report_metrics silently
        # drops roc_auc when y_proba is absent.
        meta_proba = meta.predict_proba(oof_meta)

        # Score the stack in the workflow's configured target metric so the
        # best_model tracker can compare stacking against the fit_* baseline
        # on equal footing. metric_name was already resolved by the guard
        # above (_resolve_winning_metric falls back to accuracy when the
        # configured metric isn't one compute_report_metrics knows).
        from governor_ds_tools.tools._helpers import (
            compute_report_metrics,
        )

        computed = compute_report_metrics(
            [metric_name],
            y,
            meta_preds,
            is_classification=True,
            y_proba=meta_proba,
        )
        oof_score = float(computed.get(metric_name, 0.0))
        meta_cls_name = "LogisticRegressionCV"
    else:
        # Regression: use raw predictions
        oof_meta = np.zeros((n_samples, n_models), dtype=np.float64)

        for fold_idx, (train_idx, val_idx) in enumerate(
            cv_strategy.split(x, y, groups=cv_groups),
        ):
            x_tr, x_val = x.iloc[train_idx], x.iloc[val_idx]
            y_tr = y.iloc[train_idx]
            for m_idx, base in enumerate(models):
                clone = _clone_without_early_stopping(base)
                clone.fit(x_tr, y_tr)
                oof_meta[val_idx, m_idx] = clone.predict(x_val)
            progress(f"stacking fold {fold_idx + 1}/{params.cv} complete")

        # Pre-meta correlation guard (item C), regression branch. As in the
        # classification branch, the OOF loop above has already run, so this
        # guards the meta-fit and best_model tracking, not the CV cost.
        from governor_ds_tools.tools._helpers import (
            _resolve_winning_metric,
        )

        metric_name = _resolve_winning_metric(
            await _get_target_metric(ledger),
            is_classification=False,
        )
        refuse_msg, corr_note = _base_oof_correlation_guard(
            oof_meta,
            model_names,
            is_classification=False,
            n_classes=None,
            y=y,
            metric_name=metric_name,
        )
        if refuse_msg:
            return ToolResult(message=refuse_msg)

        from sklearn.linear_model import Ridge

        meta = Ridge(alpha=1.0, random_state=42)
        meta.fit(oof_meta, y)
        meta_preds = meta.predict(oof_meta)
        # Score in the workflow's configured target metric so the stack is
        # directly comparable to fit_* baselines in best_model tracking:
        # previously hardcoded r2 here silently clobbered a tracked rmse
        # best because the tracker couldn't compare across metrics.
        # metric_name was already resolved by the guard above.
        from governor_ds_tools.tools._helpers import (
            compute_report_metrics,
        )

        computed = compute_report_metrics(
            [metric_name],
            y,
            meta_preds,
            is_classification=False,
        )
        oof_score = float(computed.get(metric_name, 0.0))
        meta_cls_name = "Ridge"

    # Refit bases on (x, y) so inference shares a distribution with
    # the OOF clones the meta was tuned against. The originally
    # passed-in bases were trained on the full x_train; the meta only
    # ever saw OOF predictions from clones trained on cv folds of x.
    progress(f"refitting {n_models} bases on stacking train set{stack_note}")
    refit_bases: list[Any] = []
    for base in models:
        clone = _clone_without_early_stopping(base)
        clone.fit(x, y)
        refit_bases.append(clone)

    # Store stacking components, wrap meta + base models for downstream eval
    stacking_bundle = {
        "meta": meta,
        "base_models": refit_bases,
        "n_classes": n_classes if cls else None,
        "is_classification": cls,
    }
    await ledger.put("stacked_model", stacking_bundle)
    # Keep the auxiliary key consistent with the bundle so a future
    # caller reading stacking_base_models gets the same estimators the
    # stack actually uses at inference.
    await ledger.put("stacking_base_models", refit_bases)
    await ledger.put("model", stacking_bundle)

    # Persist the split so downstream fit_*/evaluation tools reuse it.
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    # Score the stack on the held-out 20% so the number entered into
    # best_model tracking is methodology-comparable to fit_*. The OOF
    # score stays as auxiliary reporting. For classification stacks,
    # also supply the meta-learner's predicted probabilities so
    # roc_auc / other probability-based metrics evaluate the stack
    # instead of silently zeroing out.
    from governor_ds_tools.tools.evaluation import (
        _predict_stacking_bundle,
        _predict_stacking_bundle_proba,
    )

    holdout_preds = _predict_stacking_bundle(stacking_bundle, x_test)
    holdout_proba = _predict_stacking_bundle_proba(stacking_bundle, x_test) if cls else None
    holdout_metrics = compute_report_metrics(
        [metric_name],
        y_test,
        holdout_preds,
        is_classification=cls,
        y_proba=holdout_proba,
    )
    holdout_score = float(holdout_metrics.get(metric_name, 0.0))

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        stacking_bundle,
        float(holdout_score),
        metric_name,
        all_metrics={metric_name: float(holdout_score), f"{metric_name}_oof": float(oof_score)},
        feature_columns=feature_cols,
        target_col=params.target_col,
        fit_tool="stack_models",
        fit_params={
            "base_models": list(model_names),
            "meta_learner": meta_cls_name,
            "cv": params.cv,
        },
    )

    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=float(holdout_score),
    )
    split_note = format_split_note(split)
    # Surface large OOF/holdout gaps as a diagnostic warning so the agent
    # interprets the score correctly. Without this, prior runs interpreted
    # the gap as "bad base model" and dropped good bases. See
    # ``detect_leakage_signature`` docstring.
    from governor_ds_tools.tools._helpers import detect_leakage_signature

    leak_warning = detect_leakage_signature(
        oof_score=float(oof_score),
        holdout_score=float(holdout_score),
        n_holdout=len(y_test),
        metric_name=metric_name,
    )
    leak_note = f" {leak_warning}" if leak_warning else ""
    # Surface both holdout and OOF in metrics so the client-side
    # scorecard can detect OOF/holdout gaps in its reflection step.
    # The holdout is the canonical score (first entry); OOF is logged
    # under ``{metric}_oof`` so downstream consumers can pair them.
    return ToolResult(
        message=(
            f"Stacking ensemble built: {n_models} base models -> {meta_cls_name}{stack_note}{split_note}. "
            f"Test {metric_name}: {holdout_score:.4f} (OOF mean: {oof_score:.4f}). "
            f"Stored as 'model' and 'stacked_model'.{best_note}{leak_note}{corr_note}"
        ),
        metrics={
            metric_name: round(float(holdout_score), 6),
            f"{metric_name}_oof": round(float(oof_score), 6),
        },
    )


# ---------------------------------------------------------------------------
# Cross-iteration model blending
#
# Blend the best model from each FE->Modeling iteration of a single run.
# Each iteration's best model was fit on a different feature set, so the
# blend captures decorrelation from feature variance, a diversity axis
# the within-iteration stack_models can't reach. The bases come from the
# _iteration_best_model_* archive the engine writes at each Modeling exit.
# See designs/cross-iteration-blending.md.
# ---------------------------------------------------------------------------


class _RankAverageMeta:
    """Parameter-free averaging meta-learner for cross-iteration blending.

    Averages the per-base predictions (class probabilities for
    classification, raw values for regression). Implements the
    predict / predict_proba contract the stacking-bundle dispatch
    (``_predict_stacking_bundle``) expects, so a blend bundle using it
    round-trips through calc_metrics / eval_report unchanged. Nothing is
    learned from ``y`` beyond the class labels, so in-sample and
    cross-validated scores coincide.
    """

    def __init__(
        self,
        *,
        is_classification: bool,
        n_bases: int,
        n_classes: int | None,
    ) -> None:
        self.is_classification = is_classification
        self.n_bases = n_bases
        self.n_classes = n_classes
        self.classes_: Any = None

    def fit(self, _x: Any, y: Any = None) -> _RankAverageMeta:
        if self.is_classification and y is not None:
            self.classes_ = np.unique(np.asarray(y))
        return self

    def predict_proba(self, x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        reshaped = arr.reshape(arr.shape[0], self.n_bases, self.n_classes)  # type: ignore[arg-type]  # n_classes is set for a multiclass bundle
        avg = reshaped.mean(axis=1)
        row_sums = avg.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return avg / row_sums

    def predict(self, x: Any) -> Any:
        if self.is_classification:
            idx = np.argmax(self.predict_proba(x), axis=1)
            return self.classes_[idx] if self.classes_ is not None else idx
        return np.asarray(x, dtype=float).mean(axis=1)


class _IsotonicMeta:
    """Isotonic-calibration meta-learner for cross-iteration blending.

    Fits a monotonic map from the *mean* base score to the target.
    Binary classification calibrates the mean positive-class
    probability; regression calibrates the mean prediction. Multiclass
    has no clean single-score isotonic form, so it degrades to plain
    averaging (same as :class:`_RankAverageMeta`).
    """

    def __init__(
        self,
        *,
        is_classification: bool,
        n_bases: int,
        n_classes: int | None,
    ) -> None:
        self.is_classification = is_classification
        self.n_bases = n_bases
        self.n_classes = n_classes
        self.classes_: Any = None
        self._iso: Any = None

    def _mean_proba(self, x: Any) -> Any:
        arr = np.asarray(x, dtype=float)
        reshaped = arr.reshape(arr.shape[0], self.n_bases, self.n_classes)  # type: ignore[arg-type]  # n_classes is set for a multiclass bundle
        avg = reshaped.mean(axis=1)
        row_sums = avg.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return avg / row_sums

    def fit(self, x: Any, y: Any) -> _IsotonicMeta:
        from sklearn.isotonic import IsotonicRegression

        y_arr = np.asarray(y)
        if self.is_classification:
            self.classes_ = np.unique(y_arr)
            if len(self.classes_) == 2:
                pos = self._mean_proba(x)[:, 1]
                y_bin = (y_arr == self.classes_[1]).astype(float)
                self._iso = IsotonicRegression(
                    out_of_bounds="clip",
                    y_min=0.0,
                    y_max=1.0,
                ).fit(pos, y_bin)
        else:
            mean_pred = np.asarray(x, dtype=float).mean(axis=1)
            self._iso = IsotonicRegression(out_of_bounds="clip").fit(
                mean_pred,
                y_arr.astype(float),
            )
        return self

    def predict_proba(self, x: Any) -> Any:
        avg = self._mean_proba(x)
        if self._iso is None:  # multiclass fallback
            return avg
        p1 = np.clip(self._iso.predict(avg[:, 1]), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, x: Any) -> Any:
        if self.is_classification:
            idx = np.argmax(self.predict_proba(x), axis=1)
            return self.classes_[idx] if self.classes_ is not None else idx
        mean_pred = np.asarray(x, dtype=float).mean(axis=1)
        return mean_pred if self._iso is None else self._iso.predict(mean_pred)


def _make_iteration_blend_meta(
    meta_learner: str,
    *,
    is_classification: bool,
    n_bases: int,
    n_classes: int | None,
) -> Any:
    """Construct a fresh meta-learner. Called once for the stored bundle
    and once per fold in the honest-score CV loop, so each call must be
    independent (no shared fitted state)."""
    if meta_learner == "rank_average":
        return _RankAverageMeta(
            is_classification=is_classification,
            n_bases=n_bases,
            n_classes=n_classes,
        )
    if meta_learner == "isotonic":
        return _IsotonicMeta(
            is_classification=is_classification,
            n_bases=n_bases,
            n_classes=n_classes,
        )
    # logistic (default)
    if is_classification:
        from sklearn.linear_model import LogisticRegressionCV

        return LogisticRegressionCV(
            Cs=10,
            cv=5,
            max_iter=1000,
            random_state=42,
            scoring="neg_log_loss",
        )
    from sklearn.linear_model import RidgeCV

    return RidgeCV()


async def blend_iteration_models(
    ledger: Ledger,
    params: BlendIterationModelsParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Blend the archived best model from each prior FE->Modeling iteration."""
    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
        prepare_tree_features,
    )
    from governor_ds_tools.tools.archive import (
        discover_iteration_archives,
    )
    from governor_ds_tools.tools.evaluation import (
        _align_columns_to_base,
        _is_seed_ensemble,
        _is_stacking_bundle,
        _model_expected_features,
        _normalize_tree_feature_name,
    )

    progress = progress_cb or _noop_progress

    archives = await discover_iteration_archives(ledger)
    if len(archives) < params.min_iterations:
        return ToolResult(
            message=(
                f"blend_iteration_models needs at least {params.min_iterations} "
                f"archived iteration models; found {len(archives)} "
                f"('_iteration_best_model_*' in the ledger). Cross-iteration "
                f"blending only helps once two or more FE->Modeling iterations "
                f"have each produced a best_model."
            ),
        )

    # Prefer the held-out split for fitting + scoring the meta-learner;
    # fall back to the source dataset when no holdout exists.
    try:
        df: pd.DataFrame = await ledger.get(params.test_data)
        eval_source = params.test_data
    except KeyError:
        df = await ledger.get(params.dataset)
        eval_source = params.dataset

    y = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="blend_iteration_models",
    )
    x = df[feature_cols]
    cls = _is_classification(y)

    # Compute the holdout's row_id_hash for cross-checking against each
    # archived iteration's OOF entry, bases trained on a different
    # 80/20 split have leaked holdout rows and must be rejected.
    holdout_hash = ordered_row_id_hash(df.index)

    try:
        manifest = await ledger.get("_oof_manifest")
    except KeyError:
        manifest = {"models": {}}
    oof_models = manifest.get("models", {})

    # Filter the archive down to single-estimator bases that can still
    # predict on the current holdout. Each iteration was fit on a
    # DIFFERENT feature set, that feature variance is the whole point of
    # cross-iteration blending, so this is a SUBSET check, not the
    # equality drift-check used elsewhere: a base is usable as long as the
    # holdout contains every column it was trained on (``_align_columns_to_base``
    # then extracts exactly those). A base whose feature was dropped by
    # later FE can't predict here and is skipped with a note. Ensemble
    # bundles also can't nest as bases (the dict has no predict_proba).
    holdout_norm = {_normalize_tree_feature_name(c) for c in x.columns}
    base_models: list[Any] = []
    base_iters: list[int] = []
    skipped: list[str] = []
    for iter_n, model, _config in archives:
        if _is_stacking_bundle(model) or _is_seed_ensemble(model):
            skipped.append(f"iter {iter_n} (ensemble bundle, not a single estimator)")
            continue

        # row_id_hash validation: reject bases whose OOF was computed on
        # a different holdout split (training rows leaked into eval).
        # With multi-model_key iterations, require ALL OOF entries for
        # the iteration to mismatch before skipping, any matching
        # entry proves the split was aligned.
        _iter_hashes = [
            oof_entry.get("row_id_hash")
            for oof_entry in oof_models.values()
            if oof_entry.get("iteration") == iter_n
        ]
        _has_entries = any(h for h in _iter_hashes)
        _any_match = any(h == holdout_hash for h in _iter_hashes if h)
        if _has_entries and not _any_match:
            skipped.append(
                f"iter {iter_n} (row_id_hash mismatch: base trained "
                f"on a different 80/20 split than the current holdout)"
            )
            continue

        expected = _model_expected_features(model)
        if expected is not None:
            missing = [c for c in expected if _normalize_tree_feature_name(c) not in holdout_norm]
            if missing:
                skipped.append(f"iter {iter_n} (trained on {missing} absent from holdout)")
                continue
        if cls and not hasattr(model, "predict_proba"):
            skipped.append(f"iter {iter_n} (no predict_proba for a classification blend)")
            continue
        base_models.append(model)
        base_iters.append(iter_n)

    # Predict each surviving base and assemble the meta-feature matrix.
    n_classes = int(y.nunique()) if cls else None
    base_vectors: list[np.ndarray] = []  # 1-D per-base score for correlation
    proba_blocks: list[np.ndarray] = []  # (n, n_classes) per base (cls only)
    pred_cols: list[np.ndarray] = []  # (n,) per base (regression)
    kept_models: list[Any] = []
    kept_iters: list[int] = []
    for model, iter_n in zip(base_models, base_iters, strict=True):
        x_for_base = _align_columns_to_base(model, x)
        if cls:
            proba = np.asarray(model.predict_proba(x_for_base), dtype=float)
            if proba.shape[1] != n_classes:
                skipped.append(f"iter {iter_n} (class set differs from holdout)")
                continue
            proba_blocks.append(proba)
            base_vectors.append(proba[:, 1] if n_classes == 2 else proba.max(axis=1))
        else:
            pred = np.asarray(model.predict(x_for_base), dtype=float)
            pred_cols.append(pred)
            base_vectors.append(pred)
        kept_models.append(model)
        kept_iters.append(iter_n)

    if len(kept_models) < params.min_iterations:
        detail = f" Skipped: {'; '.join(skipped)}." if skipped else ""
        return ToolResult(
            message=(
                f"blend_iteration_models found {len(archives)} archived "
                f"iteration(s) but only {len(kept_models)} are usable as "
                f"blend bases (need >= {params.min_iterations}).{detail}"
            ),
        )

    n_bases = len(kept_models)
    meta_features = np.hstack(proba_blocks) if cls else np.column_stack(pred_cols)

    progress(
        f"blending {n_bases} iteration models (iters {kept_iters}) on "
        f"{len(x):,} rows ({eval_source}), meta={params.meta_learner}"
    )

    # Pairwise correlation of base score vectors, low correlation is the
    # success signal for cross-iteration blending. Reported so the agent
    # can judge whether the blend is worth keeping.
    corr_matrix = np.corrcoef(np.vstack(base_vectors)) if n_bases > 1 else np.array([[1.0]])
    off_diag = corr_matrix[np.triu_indices(n_bases, k=1)]
    mean_corr = float(np.mean(off_diag)) if off_diag.size else float("nan")

    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification=cls)

    # Per-base holdout scores. NOTE: biased upward by partial training
    # leakage, earlier iterations were fit on splits that overlap this
    # holdout. Use the blend score vs. the latest iteration's score for
    # the honest lift comparison, not these per-base numbers.
    per_base: list[tuple[int, float]] = []
    for iter_n, model in zip(kept_iters, kept_models, strict=True):
        x_for_base = _align_columns_to_base(model, x)
        if cls:
            proba = np.asarray(model.predict_proba(x_for_base), dtype=float)
            preds = np.unique(y)[np.argmax(proba, axis=1)]
            scored = compute_report_metrics(
                [metric_name],
                y,
                preds,
                is_classification=True,
                y_proba=proba,
            )
        else:
            preds = model.predict(x_for_base)
            scored = compute_report_metrics(
                [metric_name],
                y,
                preds,
                is_classification=False,
            )
        per_base.append((iter_n, float(scored.get(metric_name, 0.0))))

    # Honest blend score: cross-validate the meta-learner over the fixed
    # base-prediction matrix. The bases stay frozen; only the meta sees
    # fresh splits, so the meta can't overfit the rows it's scored on.
    from sklearn.model_selection import KFold, StratifiedKFold

    classes = np.unique(y)
    splitter = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if cls
        else KFold(n_splits=5, shuffle=True, random_state=42)
    )
    y_arr = np.asarray(y)
    score_note = ""
    try:
        if cls:
            cv_proba = np.zeros((len(y_arr), n_classes), dtype=float)  # type: ignore[type-var]  # n_classes is set for a multiclass target
            for tr_idx, val_idx in splitter.split(meta_features, y_arr):
                fold_meta = _make_iteration_blend_meta(
                    params.meta_learner,
                    is_classification=True,
                    n_bases=n_bases,
                    n_classes=n_classes,
                )
                fold_meta.fit(meta_features[tr_idx], y_arr[tr_idx])
                cv_proba[val_idx] = fold_meta.predict_proba(meta_features[val_idx])
            cv_pred = classes[np.argmax(cv_proba, axis=1)]
            scored = compute_report_metrics(
                [metric_name],
                y,
                cv_pred,
                is_classification=True,
                y_proba=cv_proba,
            )
        else:
            cv_pred = np.zeros(len(y_arr), dtype=float)
            for tr_idx, val_idx in splitter.split(meta_features, y_arr):
                fold_meta = _make_iteration_blend_meta(
                    params.meta_learner,
                    is_classification=False,
                    n_bases=n_bases,
                    n_classes=None,
                )
                fold_meta.fit(meta_features[tr_idx], y_arr[tr_idx])
                cv_pred[val_idx] = fold_meta.predict(meta_features[val_idx])
            scored = compute_report_metrics(
                [metric_name],
                y,
                cv_pred,
                is_classification=False,
            )
        blend_score = float(scored.get(metric_name, 0.0))
    except Exception:
        logger.warning(
            "blend_iteration_models CV scoring failed; falling back to in-sample meta fit.",
            exc_info=True,
        )
        score_note = " (in-sample fallback, CV scoring unavailable)"
        in_meta = _make_iteration_blend_meta(
            params.meta_learner,
            is_classification=cls,
            n_bases=n_bases,
            n_classes=n_classes,
        )
        in_meta.fit(meta_features, y_arr)
        if cls:
            proba = in_meta.predict_proba(meta_features)
            preds = classes[np.argmax(proba, axis=1)]
            scored = compute_report_metrics(
                [metric_name],
                y,
                preds,
                is_classification=True,
                y_proba=proba,
            )
        else:
            preds = in_meta.predict(meta_features)
            scored = compute_report_metrics(
                [metric_name],
                y,
                preds,
                is_classification=False,
            )
        blend_score = float(scored.get(metric_name, 0.0))

    # Fit the final meta on all base predictions for the stored bundle.
    meta = _make_iteration_blend_meta(
        params.meta_learner,
        is_classification=cls,
        n_bases=n_bases,
        n_classes=n_classes,
    )
    meta.fit(meta_features, y_arr)

    # Stored as a stacking-shaped bundle so the existing predict dispatch
    # (calc_metrics / eval_report / train_final_model) handles it: each
    # base subsets the input to its own trained columns at predict time.
    blend_bundle = {
        "meta": meta,
        "base_models": kept_models,
        "n_classes": n_classes,
        "is_classification": cls,
    }
    await ledger.put("iteration_blend_model", blend_bundle)
    await ledger.put("model", blend_bundle)

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        blend_bundle,
        float(blend_score),
        metric_name,
        all_metrics={metric_name: float(blend_score)},
        feature_columns=list(x.columns),
        target_col=params.target_col,
        fit_tool="blend_iteration_models",
        fit_params={
            "iterations": list(kept_iters),
            "meta_learner": params.meta_learner,
        },
    )

    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=float(blend_score),
    )
    base_summary = ", ".join(f"iter{it}={sc:.4f}" for it, sc in per_base)
    skip_note = f" Skipped: {'; '.join(skipped)}." if skipped else ""
    corr_note = (
        f" Mean pairwise base correlation: {mean_corr:.3f}" if not np.isnan(mean_corr) else ""
    )
    return ToolResult(
        message=(
            f"Cross-iteration blend of {n_bases} iteration models "
            f"(iters {kept_iters}) -> {params.meta_learner}{score_note}. "
            f"Blend {metric_name}: {blend_score:.4f}.{corr_note}. "
            f"Per-base holdout {metric_name} (leak-biased upward): {base_summary}. "
            f"Compare the blend score against the latest iteration's score, "
            f"not the per-base numbers.{skip_note}{best_note}"
        ),
        metrics={metric_name: round(float(blend_score), 6)},
    )


# ---------------------------------------------------------------------------
# Seed ensemble (variance-reduction polish)
# ---------------------------------------------------------------------------


# Per-library, the parameter name a tree estimator expects for its
# random seed. CatBoost is the odd one, sklearn-wrapper uses
# random_seed instead of random_state.
_SEED_PARAM_BY_MODEL_TYPE: dict[str, str] = {
    "xgboost": "random_state",
    "lightgbm": "random_state",
    "catboost": "random_seed",
    "random_forest": "random_state",
    "histgb": "random_state",
}


def _build_seed_clone(
    model_type: str,
    base_params: dict[str, Any],
    seed: int,
    *,
    is_classification: bool,
    cat_feature_names: list[str] | None = None,
) -> Any:
    """Construct an unfit estimator with the shared params + this seed.

    ``cat_feature_names`` is honored only for CatBoost (the other
    libraries auto-detect ``category`` dtype). Each seed-clone gets
    the same cat_features so all bases see the same categorical
    encoding contract.
    """
    seed_key = _SEED_PARAM_BY_MODEL_TYPE[model_type]
    p = dict(base_params)
    # Strip any caller-supplied seed under either name so we don't
    # collide with the per-seed override.
    p.pop("random_state", None)
    p.pop("random_seed", None)
    p[seed_key] = seed
    # LightGBM is chatty by default in non-CV contexts.
    if model_type == "lightgbm":
        p.setdefault("verbose", -1)
    elif model_type == "catboost":
        p.setdefault("verbose", 0)
        _maybe_set_catboost_cat_features(
            p,
            "catboost",
            cat_feature_names or [],
        )
    if model_type == "xgboost":
        cls = XGBClassifier if is_classification else XGBRegressor
    elif model_type == "lightgbm":
        cls = LGBMClassifier if is_classification else LGBMRegressor
    elif model_type == "catboost":
        cls = CatBoostClassifier if is_classification else CatBoostRegressor
    elif model_type == "histgb":
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        cls = HistGradientBoostingClassifier if is_classification else HistGradientBoostingRegressor
    else:  # random_forest
        cls = RandomForestClassifier if is_classification else RandomForestRegressor
    return cls(**p)


async def fit_seed_ensemble(
    ledger: Ledger,
    params: FitSeedEnsembleParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train N seed-clones of one model family and average their predictions.

    Seed-blending exploits the variance from random initialization
    (tree split sampling, row sub-sampling, column sub-sampling) that
    a single fit happens to land in. Averaging N independently-seeded
    fits keeps the bias of the chosen architecture but cuts the
    variance term, typically gaining 0.002-0.004 on rank-based metrics
    like roc_auc. Use AFTER hyperparameter search has settled the
    shared ``params``, seed-blending a bad hyperparameter region just
    averages a bad ceiling.

    Bundle shape:
      {
        "mode": "seed_ensemble",
        "base_models": [...],
        "is_classification": bool,
        "n_classes": int | None,
        "feature_names_in_": ndarray,
      }
    Downstream tools dispatch on ``mode``: calc_metrics / eval_report
    / stack_models can all consume the bundle transparently via the
    helpers in evaluation.py.
    """
    progress = progress_cb or _noop_progress

    if not (2 <= params.n_seeds <= 20):
        return ToolResult(
            message=(
                f"Error: n_seeds={params.n_seeds} is out of range [2, 20]. "
                f"Below 2 isn't an ensemble; above 20 saturates and wastes "
                f"budget, seed variance plateaus around 10."
            ),
        )

    reserved_err = reject_reserved_split_dataset(params.dataset, "fit_seed_ensemble")
    if reserved_err:
        return ToolResult(message=reserved_err, refusal_code=RESERVED_SPLIT)

    split = await load_or_split_train_test(
        ledger,
        params.dataset,
        params.target_col,
        caller="fit_seed_ensemble",
    )
    x_train, x_test = split.x_train, split.x_test
    y_train, y_test = split.y_train, split.y_test
    label_encoder = split.encoder
    feature_cols = list(x_train.columns)

    cls = _is_classification(y_train)
    base_params: dict[str, Any] = dict(params.params or {})
    # For CatBoost, identify category-dtype columns so every seed-clone
    # gets the same cat_features list. Other libraries auto-detect.
    cat_feature_names = categorical_column_names(x_train) if params.model_type == "catboost" else []

    # Per-seed fits are independent, sequence seeds deterministically
    # from a fixed base so the ensemble is reproducible across reruns.
    seeds = list(range(42, 42 + params.n_seeds))
    base_models: list[Any] = []

    progress(
        f"fitting seed ensemble: {params.n_seeds} × {params.model_type} on "
        f"{len(x_train):,} rows, seeds={seeds[0]}..{seeds[-1]}"
    )
    for i, seed in enumerate(seeds, start=1):
        model = _build_seed_clone(
            params.model_type,
            base_params,
            seed,
            is_classification=cls,
            cat_feature_names=cat_feature_names,
        )
        fit_kwargs: dict[str, Any] = {}
        if params.early_stopping_rounds is not None:
            # Each base sees the same held-out test as its eval set.
            # This is consistent with how fit_xgboost / fit_lightgbm /
            # fit_catboost wire early stopping individually.
            if params.model_type == "xgboost":
                # Set on the constructor for xgboost, passing in fit()
                # is deprecated in newer xgboost releases.
                model.set_params(early_stopping_rounds=params.early_stopping_rounds)
                fit_kwargs["eval_set"] = [(x_test, y_test)]
                fit_kwargs["verbose"] = False
            elif params.model_type == "lightgbm":
                from lightgbm import early_stopping

                fit_kwargs["eval_set"] = [(x_test, y_test)]
                fit_kwargs["callbacks"] = [
                    early_stopping(
                        params.early_stopping_rounds,
                        verbose=False,
                    )
                ]
            elif params.model_type == "catboost":
                model.set_params(early_stopping_rounds=params.early_stopping_rounds)
                fit_kwargs["eval_set"] = (x_test, y_test)
            # random_forest doesn't support early_stopping_rounds; ignore silently.
        model.fit(x_train, y_train, **fit_kwargs)
        if params.model_type == "catboost":
            _set_catboost_feature_names(model, feature_cols)
        base_models.append(model)
        progress(f"  seed {seed} ({i}/{params.n_seeds}) fit")

    # Build the bundle. feature_names_in_ comes from the first base:
    # all clones are identical architectures, so any base would do.
    first = base_models[0]
    if hasattr(first, "feature_names_in_"):
        feature_names_in_ = list(first.feature_names_in_)
    elif hasattr(first, "feature_name_"):
        feature_names_in_ = list(first.feature_name_())
    else:
        feature_names_in_ = list(feature_cols)

    n_classes = int(np.unique(y_train).size) if cls else None
    bundle = {
        "mode": "seed_ensemble",
        "base_models": base_models,
        "is_classification": cls,
        "n_classes": n_classes,
        "model_type": params.model_type,
        "seeds": seeds,
        # Mirror the sklearn estimator surface so calc_metrics /
        # _check_feature_schema can read this off the bundle the same
        # way they read it off a single fit. The helper functions
        # in evaluation._model_expected_features look for one of
        # ['feature_names_in_', 'feature_name_', 'feature_names_']
        # on a dict member too.
        "feature_names_in_": np.asarray(feature_names_in_),
    }

    # Score the bundle on the held-out split, same machinery as a
    # single fit so the entry into best_model tracking is comparable.
    from governor_ds_tools.tools._helpers import (
        _resolve_winning_metric,
        compute_report_metrics,
        get_report_metric_names,
    )
    from governor_ds_tools.tools.evaluation import (
        _predict_seed_ensemble,
        _predict_seed_ensemble_proba,
    )

    holdout_preds = _predict_seed_ensemble(bundle, x_test)
    holdout_proba = _predict_seed_ensemble_proba(bundle, x_test) if cls else None
    configured = await _get_target_metric(ledger)
    metric_name = _resolve_winning_metric(configured, is_classification=cls)
    report_names = await get_report_metric_names(ledger, fallback=metric_name)
    names_to_compute = list(dict.fromkeys([*report_names, metric_name]))
    all_metrics = compute_report_metrics(
        names_to_compute,
        y_test,
        holdout_preds,
        is_classification=cls,
        y_proba=holdout_proba,
    )
    if metric_name in all_metrics:
        score = all_metrics[metric_name]
    else:
        # compute_report_metrics couldn't evaluate the resolved metric.
        # Fall back to a hand-computed accuracy on the averaged preds.
        from sklearn.metrics import accuracy_score, r2_score

        score = float(
            accuracy_score(y_test, holdout_preds) if cls else r2_score(y_test, holdout_preds)
        )
        all_metrics[metric_name] = score

    await ledger.put("model", bundle)
    await ledger.put("model_seed_ensemble", bundle)
    train_df = x_train.copy()
    train_df[params.target_col] = y_train
    test_df = x_test.copy()
    test_df[params.target_col] = y_test
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    # Persist OOF + unlabeled-test predictions so logit_stack,
    # diversity_report, and hill_climb_ensemble can consume them.
    # persist_oof_predictions expects a sklearn-like model for unlabeled
    # prediction, but the bundle is a dict, compute pred arrays manually.
    from governor_ds_tools.tools._helpers import (
        _qualified_oof_name,
        persist_oof_predictions,
    )

    try:
        await persist_oof_predictions(
            ledger,
            fit_tool="fit_seed_ensemble",
            y_test=y_test,
            y_pred=holdout_preds,
            y_proba=holdout_proba,
            score=float(score),
            metric_name=metric_name,
            model=None,
            feature_columns=None,
            is_classification=cls,
        )
        # Manually add unlabeled predictions (persist_oof_predictions
        # skipped them because model=None).
        try:
            pred_df = await ledger.get("unlabelled_test")
        except KeyError:
            pred_df = None
        if pred_df is not None:
            import pandas as pd

            if isinstance(pred_df, pd.DataFrame):
                avail_cols = [c for c in feature_cols if c in pred_df.columns]
                if avail_cols == feature_cols:
                    x_pred = pred_df[feature_cols]
                    if params.model_type != "catboost":
                        x_pred = encode_categoricals_as_codes(x_pred)
                    qualified, _ = await _qualified_oof_name(ledger, "fit_seed_ensemble")
                    oof_key = f"_oof_{qualified}"
                    oof_data = await ledger.get(oof_key)
                    try:
                        pred_preds = _predict_seed_ensemble(bundle, x_pred)
                        oof_data["pred_pred"] = np.asarray(pred_preds)
                    except Exception:
                        logger.warning(
                            "fit_seed_ensemble: predict on unlabelled_test failed",
                            exc_info=True,
                        )
                    if cls:
                        try:
                            pred_proba = _predict_seed_ensemble_proba(bundle, x_pred)
                            if pred_proba is not None:
                                oof_data["pred_proba"] = np.asarray(pred_proba)
                        except Exception:
                            logger.warning(
                                "fit_seed_ensemble: predict_proba on unlabelled_test failed",
                                exc_info=True,
                            )
                    await ledger.put(oof_key, oof_data)
                    if "pred_pred" in oof_data or "pred_proba" in oof_data:
                        try:
                            oof_manifest = await ledger.get("_oof_manifest")
                        except KeyError:
                            oof_manifest = {"models": {}}
                        entry = oof_manifest["models"].get(qualified, {})
                        entry["n_pred_rows"] = len(pred_df)
                        entry["pred_row_id_hash"] = ordered_row_id_hash(
                            pred_df.index,
                        )
                        oof_manifest["models"][qualified] = entry
                        await ledger.put("_oof_manifest", oof_manifest)
    except Exception:
        logger.warning(
            "fit_seed_ensemble: persist_oof_predictions failed",
            exc_info=True,
        )

    is_new_best, prior_best, prior_metric = await maybe_update_best_model(
        ledger,
        bundle,
        float(score),
        metric_name,
        all_metrics=all_metrics,
        feature_columns=feature_cols,
        target_col=params.target_col,
        fit_tool="fit_seed_ensemble",
        fit_params={
            "model_type": params.model_type,
            "n_seeds": params.n_seeds,
            "seeds": seeds,
            "shared_params": _safe_params(base_params),
            "early_stopping_rounds": params.early_stopping_rounds,
        },
    )

    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        metric_name,
        prior_metric,
        current_score=score,
    )
    split_note = format_split_note(split)
    encoded_note = " (auto-encoded string labels)" if label_encoder else ""
    return ToolResult(
        message=(
            f"Trained seed ensemble: {params.n_seeds} × {params.model_type} "
            f"(seeds {seeds[0]}-{seeds[-1]}){encoded_note}{split_note}. "
            f"Test {metric_name}: {score:.4f}. "
            f"Stored as 'model' and 'model_seed_ensemble'.{best_note}"
        ),
        metrics={metric_name: round(score, 6)},
    )


# ---------------------------------------------------------------------------
# Threshold-optimized post-hoc calibration
# ---------------------------------------------------------------------------


class ThresholdAdjustedModel:
    """Wraps a probabilistic classifier with per-class probability weights.

    At prediction time, ``predict_proba`` is multiplied element-wise by
    ``class_weights`` before ``argmax`` / renormalization. This lets
    post-hoc optimization re-balance decisions against the target metric
    (e.g. lift minority-class recall for balanced_accuracy) without
    retraining. The wrapped object exposes the standard sklearn-ish
    classifier surface (``predict``, ``predict_proba``, ``classes_``,
    ``feature_names_in_``) so downstream tools (``calc_metrics``,
    ``cross_val``, stacking base-model role) keep working.
    """

    def __init__(self, base_model: Any, class_weights: Any) -> None:
        self.base_model = base_model
        self.class_weights = np.asarray(class_weights, dtype=np.float64)
        self.classes_ = getattr(base_model, "classes_", None)
        if hasattr(base_model, "feature_names_in_"):
            self.feature_names_in_ = base_model.feature_names_in_

    def predict_proba(self, x: Any) -> Any:
        proba = self.base_model.predict_proba(x)
        weighted = proba * self.class_weights
        # Renormalize so rows sum to 1, important for downstream consumers
        # that treat the output as probabilities (e.g. stacking meta-features).
        row_sums = weighted.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return weighted / row_sums

    def predict(self, x: Any) -> Any:
        proba = self.base_model.predict_proba(x)
        idx = np.argmax(proba * self.class_weights, axis=1)
        if self.classes_ is not None:
            return np.asarray(self.classes_)[idx]
        return idx


async def optimize_threshold(
    ledger: Ledger,
    params: OptimizeThresholdParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Find per-class probability weights that maximize the target metric.

    Binary and multiclass classification both collapse to the same search:
    optimize a weight vector ``w`` of length ``n_classes`` such that
    ``argmax(predict_proba * w)`` scores highest on the held-out test set.
    Uses Nelder-Mead over log-weights so the search stays on the positive
    orthant. Weights are normalized to mean 1 for readability; only the
    ratios affect predictions.

    Stores a :class:`ThresholdAdjustedModel` under ``model`` (replacing the
    base) and ``model_threshold_adjusted``. The base model is retained
    inside the wrapper, so agents can unwrap via ``model.base_model`` if
    needed.
    """
    from governor_ds_tools.tools._helpers import (
        prepare_tree_features,
        reject_if_best_model_stale,
    )

    stale_err = await reject_if_best_model_stale(
        ledger,
        params.model,
        "optimize_threshold",
    )
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    progress = progress_cb or _noop_progress

    model = await ledger.get(params.model)
    if isinstance(model, dict) and "meta" in model:
        return ToolResult(
            message=(
                "Error: optimize_threshold does not support stacking bundles. "
                "Optimize individual base models before stacking, or apply to "
                "a non-stacked final model."
            ),
        )
    if not hasattr(model, "predict_proba"):
        return ToolResult(
            message=(
                f"Error: {type(model).__name__} does not expose predict_proba. "
                f"Threshold optimization requires probabilistic predictions, "
                f"use a tree classifier or calibrate first."
            ),
        )

    test_df: pd.DataFrame = await ledger.get(params.test_data)
    if params.target_col not in test_df.columns:
        return ToolResult(
            message=(
                f"Error: target column {params.target_col!r} not in test_data. "
                f"Columns: {list(test_df.columns)}"
            ),
        )
    y_test = test_df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        test_df,
        {params.target_col},
        caller="optimize_threshold",
    )
    x_test = test_df[feature_cols]

    scoring = params.metric or await _get_target_metric(ledger) or "balanced_accuracy"
    from sklearn.metrics import balanced_accuracy_score, f1_score

    if scoring == "balanced_accuracy":

        def metric_fn(y_true: Any, y_pred: Any) -> float:
            return float(balanced_accuracy_score(y_true, y_pred))
    elif scoring == "f1_macro":

        def metric_fn(y_true: Any, y_pred: Any) -> float:
            return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    elif scoring == "f1_weighted":

        def metric_fn(y_true: Any, y_pred: Any) -> float:
            return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    else:
        # Unknown sklearn scorer name (e.g. "accuracy"), fall back to balanced_accuracy
        # since this tool's purpose is minority-class sensitive calibration.
        scoring = "balanced_accuracy"

        def metric_fn(y_true: Any, y_pred: Any) -> float:
            return float(balanced_accuracy_score(y_true, y_pred))

    proba = np.asarray(model.predict_proba(x_test))
    n_classes = proba.shape[1]
    classes = np.asarray(getattr(model, "classes_", np.arange(n_classes)))

    baseline_pred = classes[np.argmax(proba, axis=1)]
    baseline_score = metric_fn(y_test.to_numpy(), baseline_pred)
    progress(f"baseline {scoring}: {baseline_score:.4f} (n_classes={n_classes})")

    from scipy.optimize import minimize

    def neg_score(log_weights: Any) -> float:
        weights = np.exp(log_weights)
        y_pred = classes[np.argmax(proba * weights, axis=1)]
        return -metric_fn(y_test.to_numpy(), y_pred)

    # Initial point: uniform weights (log 0 = weights of 1). Bound search
    # implicitly via log-space (|log w| < ~3 -> w in [~0.05, ~20]).
    x0 = np.zeros(n_classes, dtype=np.float64)
    result = minimize(
        neg_score,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 500, "xatol": 1e-3, "fatol": 1e-5, "adaptive": True},
    )
    best_weights = np.exp(result.x)
    best_weights = best_weights / best_weights.mean()  # normalize to mean 1
    optimized_score = -float(result.fun)

    progress(
        f"optimized {scoring}: {optimized_score:.4f} "
        f"(weights: {[round(w, 4) for w in best_weights]})"
    )

    wrapped = ThresholdAdjustedModel(model, best_weights)
    await ledger.put("model_threshold_adjusted", wrapped)
    await ledger.put("model", wrapped)
    (
        is_new_best,
        prior_best,
        prior_metric,
        optimized_all_score,
        _,
    ) = await record_fit_as_best_if_better(
        ledger,
        model=wrapped,
        x_test=x_test,
        y_test=y_test,
        is_classification=True,
        feature_columns=list(x_test.columns),
        target_col=params.target_col,
        fit_tool="optimize_threshold",
        fit_params={
            "base_model": params.model,
            "weights": [float(w) for w in best_weights.tolist()],
        },
    )
    # Preserve the threshold-optimized score for the user-facing message;
    # the config snapshot already stores this metric inside _best_config.
    del optimized_all_score

    weights_dict = {str(c): round(float(w), 4) for c, w in zip(classes, best_weights, strict=True)}
    best_note = _format_best_model_note(
        is_new_best,
        prior_best,
        scoring,
        prior_metric,
        current_score=optimized_score,
    )
    return ToolResult(
        message=(
            f"Threshold optimization ({scoring}): "
            f"{baseline_score:.4f} -> {optimized_score:.4f} "
            f"(+{optimized_score - baseline_score:.4f}). "
            f"Class weights: {weights_dict}. "
            f"Stored as 'model' and 'model_threshold_adjusted'.{best_note}"
        ),
        metrics={scoring: round(optimized_score, 6)},
    )
