"""Evaluation tool implementations."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pandas as pd
from sklearn.model_selection import cross_val_score

from governor_ds_tools.results import (
    BEST_MODEL_STALE,
    CV_ON_RESAMPLED,
    ToolResult,
)
from governor_ds_tools.schemas import (
    CalcMetricsParams,
    CrossValParams,
    DropLowImportanceFeaturesParams,
    EvalReportParams,
    FeatureImportanceParams,
    GenerateSubmissionParams,
)
from governor_ds_tools.tools._helpers import _get_target_metric, _is_classification

# LightGBM internally replaces whitespace runs in feature names with a
# single underscore at fit time, then stores the sanitized name in
# ``feature_names_in_``. The dataset retains the original name, so a
# byte-equal schema check rejects every downstream calc_metrics call
# against a model fit on columns like ``LapTime (s)``. The 2026-05-20
# F1 pit-stop run had 5 of 5 calc_metrics calls fail this way, which
# then tripped the early-backtrack guard into 4 spurious FE↔Modeling
# loops. LightGBM itself accepts both forms at predict time, so the
# only thing actually broken is our schema check.
_LIGHTGBM_NAME_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_tree_feature_name(name: str) -> str:
    """Return a name comparable across original vs LightGBM-sanitized forms.

    Collapses any whitespace run to a single underscore, the exact
    transformation LightGBM applies inside ``feature_names_in_``.
    XGBoost preserves names as-is and so is unaffected by this
    normalization. Used by ``_check_feature_schema`` to compare
    column-name sets in a model-library-agnostic way.
    """
    return _LIGHTGBM_NAME_WHITESPACE_RE.sub("_", name)


if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger

logger = logging.getLogger(__name__)


def _noop_progress(_msg: str) -> None:
    pass


def _model_expected_features(model: Any) -> list[str] | None:
    """Return the list of feature names a fitted model was trained with,
    or ``None`` if we can't detect it.

    sklearn models expose ``feature_names_in_``, XGBoost booster uses
    ``get_booster().feature_names``, CatBoost exposes ``feature_names_``.
    LightGBM typically has ``feature_name_`` (underscore variant). The
    focal-loss adapter forwards these through ``__getattr__``. Wrapping
    in try/except is the cheapest guard against future model types.
    """
    # sklearn + our focal adapter
    if hasattr(model, "feature_names_in_"):
        try:
            return list(model.feature_names_in_)
        except Exception:  # noqa: S110
            # Model implements the attribute but accessing it raised:
            # fall through to the next detection path. Silent here
            # because the caller gets an unambiguous ``None`` result
            # from the outer function, which is the informative signal.
            pass
    # XGBoost
    try:
        booster = model.get_booster()
        if booster.feature_names:
            return list(booster.feature_names)
    except Exception:  # noqa: S110
        pass
    # CatBoost
    if hasattr(model, "feature_names_"):
        try:
            return list(model.feature_names_)
        except Exception:  # noqa: S110
            # Model implements the attribute but accessing it raised:
            # fall through to the next detection path. Silent here
            # because the caller gets an unambiguous ``None`` result
            # from the outer function, which is the informative signal.
            pass
    # LightGBM
    if hasattr(model, "feature_name_"):
        try:
            return list(model.feature_name_)
        except Exception:  # noqa: S110
            # Model implements the attribute but accessing it raised:
            # fall through to the next detection path. Silent here
            # because the caller gets an unambiguous ``None`` result
            # from the outer function, which is the informative signal.
            pass
    return None


def _check_feature_schema(
    model: Any,
    feature_cols: list[str],
    caller: str,
) -> str | None:
    """Return an error message if the model's expected feature schema
    doesn't match the current columns. ``None`` means compatible (or
    undetectable, in which case the caller proceeds optimistically).

    This catches the drift that otherwise surfaces as cryptic library
    messages like "At position 22 should be feature with name X
    (found Y)", symptoms of a best_model being scored against a
    dataset whose features have been added, dropped, or reordered since
    the model was fit.
    """
    expected = _model_expected_features(model)
    if expected is None:
        return None
    # Normalize both sides so LightGBM's stored ``LapTime_(s)`` matches
    # the dataset's ``LapTime (s)``. LightGBM accepts both forms at
    # predict time, so a byte-equal mismatch here is a false positive.
    expected_norm = {_normalize_tree_feature_name(c): c for c in expected}
    actual_norm = {_normalize_tree_feature_name(c): c for c in feature_cols}
    if set(expected_norm.keys()) == set(actual_norm.keys()):
        # Same columns in different order is fine for most models, but a
        # few (CatBoost, sometimes XGBoost) are position-sensitive. We
        # keep the order-mismatch warning soft, caller can reorder.
        return None
    missing_norm = sorted(set(expected_norm.keys()) - set(actual_norm.keys()))
    extra_norm = sorted(set(actual_norm.keys()) - set(expected_norm.keys()))
    # Surface the original names in the error so the caller sees the
    # exact strings they're working with, not the normalized form.
    missing = [expected_norm[n] for n in missing_norm]
    extra = [actual_norm[n] for n in extra_norm]
    parts = [
        f"Error: {caller} received a dataset whose feature schema has drifted "
        f"from the schema the stored model was trained on.",
    ]
    if missing:
        parts.append(f"Missing from dataset (model expects): {missing}")
    if extra:
        parts.append(f"Present in dataset (model never saw): {extra}")
    parts.append(
        "This usually means Feature Engineering added or dropped columns "
        "after the model was fit. Either re-fit the model on the current "
        "feature set, or revert the dataset to the schema that produced "
        "this model (feature_importance to inspect, drop_columns to align)."
    )
    return " ".join(parts)


async def cross_val(
    ledger: Ledger,
    params: CrossValParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Run cross-validation and return scores."""
    progress = progress_cb or _noop_progress

    from governor_ds_tools.tools._helpers import (
        build_cv_strategy,
        get_group_col,
        prepare_tree_features,
        reject_if_best_model_stale,
        reject_if_cv_on_resampled,
    )

    stale_err = await reject_if_best_model_stale(ledger, params.model, "cross_val")
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    cv_err = await reject_if_cv_on_resampled(ledger, params.dataset, "cross_val")
    if cv_err:
        return ToolResult(message=cv_err, refusal_code=CV_ON_RESAMPLED)

    df: pd.DataFrame = await ledger.get(params.dataset)
    model = await ledger.get(params.model)
    y = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="cross_val",
    )
    x = df[feature_cols]

    scoring = await _get_target_metric(ledger)

    cls = _is_classification(y)
    group_col = await get_group_col(ledger)
    groups = df[group_col] if group_col and group_col in df.columns else None
    cv_strategy, cv_groups, cv_label = build_cv_strategy(
        n_splits=params.cv,
        is_classification=cls,
        groups=groups,
    )

    progress(
        f"running {cv_label} CV on {len(x):,} rows x {x.shape[1]} features, "
        f"model={type(model).__name__}, scoring={scoring or 'default'}"
    )
    scores = cross_val_score(
        model,
        x,
        y,
        cv=cv_strategy,
        scoring=scoring,
        groups=cv_groups,
    )
    progress(f"CV complete, mean: {scores.mean():.4f} +/- {scores.std():.4f}")
    mean_score = float(scores.mean())
    std_score = float(scores.std())
    result: dict[str, Any] = {
        "mean": mean_score,
        "std": std_score,
        "scores": [float(s) for s in scores],
        "scoring": scoring or "default",
    }
    await ledger.put("cv_scores", result)
    scoring_label = scoring or "accuracy"
    return ToolResult(
        message=f"Cross-validation ({params.cv}-fold, scoring={scoring_label}): mean={mean_score:.4f} +/- {std_score:.4f}.",
        metrics={scoring_label: round(mean_score, 6)},
    )


def _align_columns_to_base(base: Any, x: Any) -> Any:
    """Reorder x's columns to match base.feature_names_in_ (or the
    library-specific equivalent) before predicting.

    CatBoost matches features by *position*, not by name, and errors
    with "At position N should be feature with name X (found Y)" when
    the column order differs between fit and predict, even when the
    column SET is identical. The 2026-05-21-13-11-53 F1 pit-stop run
    burned ~13 minutes of CV-folding time on this before failing. The
    other libraries (XGBoost/LightGBM/sklearn) tolerate reordering by
    matching on name, so the reorder is a no-op for them.

    Falls back to returning x unchanged when the base has no stored
    feature schema (rare, only the lowest-level Booster / regression
    wrappers), in which case predict will raise its own error.
    """
    expected = _model_expected_features(base)
    if expected is None:
        return x
    # Normalize for the LightGBM whitespace-to-underscore sanitization
    # we also handle in _check_feature_schema. Maps normalized-name ->
    # the actual column label in x.
    if not hasattr(x, "columns"):
        return x  # ndarray input; nothing to reorder by.
    actual_by_norm: dict[str, str] = {}
    for col in x.columns:
        actual_by_norm.setdefault(_normalize_tree_feature_name(col), col)
    reorder: list[str] = []
    for name in expected:
        norm = _normalize_tree_feature_name(name)
        if norm not in actual_by_norm:
            # A missing column would normally be a schema-drift error
            # but _check_feature_schema catches that upstream. If we
            # somehow got here without it, fall through to whatever
            # predict raises.
            return x
        reorder.append(actual_by_norm[norm])
    if reorder == list(x.columns):
        return x  # already aligned; skip the copy
    return x[reorder]


def _stacking_meta_features(bundle: dict[str, Any], x: Any) -> Any:
    """Build the meta-feature matrix for a stacking bundle on inputs x.

    Classification: per-base predict_proba concatenated column-wise.
    Regression: per-base predict stacked column-wise. Shared by the
    class-label and probability prediction paths so they always agree.
    Each base sees x reordered to its stored feature schema so
    position-sensitive models (CatBoost) don't error on a name-set
    that's right but in the wrong order.
    """
    import numpy as np

    base_models = bundle["base_models"]
    cls = bundle["is_classification"]
    if cls:
        n_classes = bundle["n_classes"]
        meta_features = np.zeros((len(x), len(base_models) * n_classes))
        for m_idx, base in enumerate(base_models):
            x_for_base = _align_columns_to_base(base, x)
            proba = base.predict_proba(x_for_base)
            start_col = m_idx * n_classes
            meta_features[:, start_col : start_col + n_classes] = proba
    else:
        meta_features = np.zeros((len(x), len(base_models)))
        for m_idx, base in enumerate(base_models):
            x_for_base = _align_columns_to_base(base, x)
            meta_features[:, m_idx] = base.predict(x_for_base)
    return meta_features


def _predict_stacking_bundle(bundle: dict[str, Any], x: Any) -> Any:
    """Class-label / regression predictions from a stacking bundle."""
    meta_features = _stacking_meta_features(bundle, x)
    return bundle["meta"].predict(meta_features)


def _predict_stacking_bundle_proba(bundle: dict[str, Any], x: Any) -> Any:
    """Class-probability predictions from a stacking bundle (classification only).

    Returns ``None`` for regression bundles or when the meta-learner
    has no predict_proba (which shouldn't happen, stack_models picks
    LogisticRegression as the classifier meta, but we guard anyway).
    Used by calc_metrics + the stack_models scoring path so roc_auc
    and other probability-based metrics actually evaluate the stack
    instead of silently falling back to 0.0.
    """
    if not bundle.get("is_classification"):
        return None
    meta = bundle["meta"]
    predict_proba = getattr(meta, "predict_proba", None)
    if not callable(predict_proba):
        return None
    return predict_proba(_stacking_meta_features(bundle, x))


def _is_seed_ensemble(model: Any) -> bool:
    """True when ``model`` is a fit_seed_ensemble bundle."""
    return isinstance(model, dict) and model.get("mode") == "seed_ensemble"


def _is_stacking_bundle(model: Any) -> bool:
    """True when ``model`` is a stack_models bundle (meta + bases)."""
    return isinstance(model, dict) and "meta" in model


def _is_logit_stack_bundle(model: Any) -> bool:
    """True when ``model`` is a logit_stack bundle."""
    return isinstance(model, dict) and "logit_stack_meta" in model


def _is_hill_climb_bundle(model: Any) -> bool:
    """True when ``model`` is a hill_climb_ensemble bundle."""
    return isinstance(model, dict) and "hill_climb_weights" in model


def _is_rank_average_bundle(model: Any) -> bool:
    """True when ``model`` is a rank_average_ensembles bundle."""
    return isinstance(model, dict) and "rank_average_of" in model


async def _eval_logit_stack(
    ledger: Any,
    bundle: dict[str, Any],
    params: EvalReportParams,
) -> ToolResult | None:
    """Evaluate a logit_stack bundle by replaying base-model predictions.

    Retrieves the base models from the ledger, runs each on test_data to
    build the meta-feature matrix, then applies the meta-learner. Returns
    ``None`` if the replay fails (missing model, schema mismatch, etc.).
    """
    import numpy as np

    from governor_ds_tools.tools._helpers import (
        _handles_native_categoricals,
        encode_categoricals_as_codes,
        prepare_tree_features,
    )

    meta_model = bundle["logit_stack_meta"]
    base_names = bundle["logit_stack_base_models"]
    is_cls = bundle.get("is_classification", True)

    existing_keys = set(await ledger.list_keys())
    if params.test_data not in existing_keys:
        return None

    df: pd.DataFrame = await ledger.get(params.test_data)
    if params.target_col not in df.columns:
        return ToolResult(
            message=(
                f"Error: target column {params.target_col!r} not in "
                f"test_data. Available: {list(df.columns)}"
            ),
        )
    y_true = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="eval_report",
    )
    x = df[feature_cols]

    meta_features = []
    for name in base_names:
        if "/" in name:
            continue
        model_key = f"model_{name.removeprefix('fit_')}" if name.startswith("fit_") else name
        if model_key not in existing_keys:
            if name not in existing_keys:
                logger.debug("logit_stack eval: base model %s not found", name)
                return None
            model_key = name
        base_model = await ledger.get(model_key)

        if _is_stacking_bundle(base_model) or _is_seed_ensemble(base_model):
            logger.debug("logit_stack eval: skipping nested bundle %s", name)
            return None

        try:
            x_base = (
                x if _handles_native_categoricals(base_model) else encode_categoricals_as_codes(x)
            )
            if is_cls:
                predict_proba_fn = getattr(base_model, "predict_proba", None)
                if callable(predict_proba_fn):
                    proba = predict_proba_fn(x_base)
                    logits = np.clip(np.log(proba / (1 - proba + 1e-15)), -30, 30)
                    if logits.ndim == 2 and logits.shape[1] == 2:
                        meta_features.append(logits[:, 1:2])
                    else:
                        meta_features.append(logits)
                else:
                    pred = base_model.predict(x_base)
                    meta_features.append(pred.reshape(-1, 1))
            else:
                pred = base_model.predict(x_base)
                meta_features.append(pred.reshape(-1, 1))
        except Exception:
            logger.debug("logit_stack eval: base model %s predict failed", name, exc_info=True)
            return None

    x_meta = np.hstack(meta_features)

    y_pred: Any
    y_proba: Any = None
    if is_cls:
        y_proba = meta_model.predict_proba(x_meta)
        y_pred = np.argmax(y_proba, axis=1)
    else:
        y_pred = meta_model.predict(x_meta)

    if is_cls:
        report, lines = _classification_eval_report(
            y_true,
            y_pred,
            y_proba,
            max_curve_points=params.max_curve_points,
            calibration_n_bins=params.calibration_n_bins,
        )
    else:
        report, lines = _regression_eval_report(y_true, y_pred)

    await ledger.put("eval_report", report)
    return ToolResult(message="\n".join(lines))


def _predict_seed_ensemble(bundle: dict[str, Any], x: Any) -> Any:
    """Averaged predictions from a seed-ensemble bundle.

    Classification: average each base's predict_proba, then argmax to
    a class label (mapped back through the first base's ``classes_``).
    Regression: average each base's predict.

    Like _stacking_meta_features, this applies per-base column
    alignment so CatBoost (positional) doesn't error when the input
    column order differs from a base's stored schema. Without that
    alignment, a seed-blend of CatBoosts after an FE column-reorder
    would die on the first base in the loop.
    """
    import numpy as np

    base_models = bundle["base_models"]
    cls = bundle["is_classification"]
    if cls:
        proba = _predict_seed_ensemble_proba(bundle, x)
        if proba is None:
            # Should be impossible, the bundle's bases must support
            # predict_proba for classification. Fall back to a vote.
            preds = np.column_stack(
                [base.predict(_align_columns_to_base(base, x)) for base in base_models]
            )
            from scipy import stats as _st

            return _st.mode(preds, axis=1, keepdims=False).mode
        # classes_ should be identical across seeds (same y_train).
        classes = np.asarray(base_models[0].classes_)
        return classes[np.argmax(proba, axis=1)]
    # Regression: just average raw predictions per row.
    preds = np.column_stack([base.predict(_align_columns_to_base(base, x)) for base in base_models])
    return preds.mean(axis=1)


def _predict_seed_ensemble_proba(bundle: dict[str, Any], x: Any) -> Any:
    """Averaged predict_proba from a seed-ensemble (classification only).

    Returns ``None`` for regression bundles or when any base lacks
    predict_proba. Each base sees x reordered to its stored feature
    schema for CatBoost compatibility.
    """
    import numpy as np

    if not bundle.get("is_classification"):
        return None
    base_models = bundle["base_models"]
    if not base_models:
        return None
    probas: list[Any] = []
    for base in base_models:
        pp = getattr(base, "predict_proba", None)
        if not callable(pp):
            return None
        probas.append(pp(_align_columns_to_base(base, x)))
    return np.mean(probas, axis=0)


async def calc_metrics(ledger: Ledger, params: CalcMetricsParams) -> ToolResult:
    """Compute classification or regression metrics.

    Defaults to the held-out split that fit tools store as ``test_data``.
    Scoring on the full training dataset would be training-leakage inflated
    (the model already saw those rows), so this tool refuses that usage when a
    separate ``test_data`` key exists in the ledger.
    """
    from governor_ds_tools.tools._helpers import (
        prepare_tree_features,
        reject_if_best_model_stale,
    )

    stale_err = await reject_if_best_model_stale(ledger, params.model, "calc_metrics")
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    # Refuse to score final_model on a held-out split. train_final_model
    # retrains on 100% of the data by design, so the rows in test_data
    # are in final_model's training set, the resulting "1.0 on
    # test_data" is a memorization score, not a generalisation score.
    # It misleads reviewers and, as the 2026-04-20 heart-disease run
    # showed, silently defeats _detect_suspected_leak by inflating the
    # evaluation-phase floor.
    if params.model == "final_model":
        try:
            on_all = await ledger.get("_final_model_trained_on_all_rows")
        except KeyError:
            on_all = False
        if on_all:
            return ToolResult(
                message=(
                    "Error: calc_metrics refused on 'final_model'. "
                    "train_final_model retrains on 100% of the data, so "
                    "the rows in test_data are in final_model's training "
                    "set, scoring it there is a memorization check, not "
                    "a generalisation estimate, and typically returns a "
                    "misleading ~1.0. For a generalisation estimate of "
                    "the same configuration, use cross_val or score "
                    "'best_model' (which retains the held-out split)."
                ),
            )

    # Guardrail: if the caller explicitly requested full-data evaluation but
    # a held-out split is available, fail loudly. Scoring on training rows
    # gave us the s6e4 mis-read where balanced_accuracy looked ~2pp higher
    # than reality.
    existing_keys = set(await ledger.list_keys())
    if params.test_data == "dataset" and "test_data" in existing_keys:
        return ToolResult(
            message=(
                "Error: test_data='dataset' scores on the full training "
                "data and is training-leakage inflated. Use the held-out "
                "split stored as 'test_data' (the default). If you want to "
                "evaluate on a separate validation set, load it to the "
                "ledger under a different key first."
            ),
        )

    if params.test_data not in existing_keys:
        return ToolResult(
            message=(
                f"Error: test_data={params.test_data!r} not found in the ledger. "
                f"Fit a model first so a held-out 'test_data' split is stored, "
                f"or load an explicit evaluation set under a ledger key."
            ),
        )

    model = await ledger.get(params.model)

    if _is_logit_stack_bundle(model):
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a logit_stack bundle (meta-learner "
                f"over pre-computed OOF arrays). It cannot predict on raw features. "
                f"Use a concrete base-model key instead (e.g. 'model_lightgbm', "
                f"'model_catboost'). The logit_stack's OOF score "
                f"was reported when it was built."
            ),
        )

    if _is_hill_climb_bundle(model):
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a hill_climb_ensemble bundle "
                f"(weighted blend over pre-computed OOF arrays). It cannot "
                f"predict on raw features. Its holdout score was reported "
                f"when it was built."
            ),
        )

    if _is_rank_average_bundle(model):
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a rank_average_ensembles bundle "
                f"(rank average over pre-computed ensemble outputs). It "
                f"cannot predict on raw features, and its outputs are ranks, "
                f"not probabilities. Its holdout score was reported when it "
                f"was built; for submission use "
                f"generate_submission(predictions='rank_average_pred')."
            ),
        )

    df: pd.DataFrame = await ledger.get(params.test_data)
    y_true = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="calc_metrics",
    )
    x = df[feature_cols]

    # Guard against feature-schema drift between fit-time and now.
    # Without this check, the underlying library emits position-level
    # errors ("At position 22 should be feature X") that are confusing
    # to the specialist. We surface a direct explanation so the agent
    # can decide to re-fit or realign the dataset.
    if not (_is_stacking_bundle(model) or _is_seed_ensemble(model)):
        schema_err = _check_feature_schema(model, feature_cols, "calc_metrics")
        if schema_err is not None:
            return ToolResult(message=schema_err)

    # Dispatch by bundle shape: stacking has a meta-learner;
    # seed_ensemble averages identically-shaped bases; otherwise a
    # plain estimator.
    if _is_stacking_bundle(model):
        y_pred = _predict_stacking_bundle(model, x)
    elif _is_seed_ensemble(model):
        y_pred = _predict_seed_ensemble(model, x)
    else:
        y_pred = model.predict(x)

    configured_metric = await _get_target_metric(ledger)

    if _is_classification(y_true):
        import numpy as np
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

        # roc_auc when the estimator can produce class probabilities.
        # Stacking bundles route through the meta-learner's predict_proba
        # via _predict_stacking_bundle_proba so AUC scoring no longer
        # silently falls back to "no proba available". Silently skip on
        # any failure, a degenerate test split (single class present)
        # or a missing predict_proba shouldn't crash the whole call.
        y_proba: Any = None
        if _is_stacking_bundle(model):
            try:
                y_proba = _predict_stacking_bundle_proba(model, x)
            except Exception:
                logger.debug("stacking predict_proba failed", exc_info=True)
                y_proba = None
        elif _is_seed_ensemble(model):
            try:
                y_proba = _predict_seed_ensemble_proba(model, x)
            except Exception:
                logger.debug("seed-ensemble predict_proba failed", exc_info=True)
                y_proba = None
        else:
            predict_proba = getattr(model, "predict_proba", None)
            if callable(predict_proba):
                try:
                    y_proba = predict_proba(x)
                except Exception:
                    y_proba = None
        if y_proba is not None:
            try:
                y_proba_arr = np.asarray(y_proba)
                if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == 2:
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_proba_arr[:, 1]),
                    )
                elif y_proba_arr.ndim == 2:
                    metrics["roc_auc"] = float(
                        roc_auc_score(
                            y_true,
                            y_proba_arr,
                            multi_class="ovr",
                            average="weighted",
                        ),
                    )
            except Exception:
                logger.debug("roc_auc skipped: scorer raised", exc_info=True)

        # Per-class recall breakdown, critical for identifying minority-class bottlenecks
        classes = sorted(y_true.unique())
        n_total = len(y_true)
        per_class: dict[str, dict[str, Any]] = {}
        for cls_val in classes:
            mask = y_true == cls_val
            n_cls = int(mask.sum())
            cls_recall = float((np.array(y_pred)[mask] == cls_val).mean()) if n_cls > 0 else 0.0
            per_class[str(cls_val)] = {
                "recall": cls_recall,
                "count": n_cls,
                "pct": round(n_cls / n_total * 100, 1),
            }
        metrics["per_class_recall"] = per_class
    else:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        metrics = {
            "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
            "r2": float(r2_score(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
        }

    # Optional per-segment breakdown, catches the "one slice silently
    # dominates overall metric" failure mode (s6e5 2023 regime year, etc.).
    # See _compute_segment_breakdown for the regime-indicator detection
    # threshold (positive-class-rate divergence > 5×).
    breakdown_data: dict[str, Any] | None = None
    breakdown_error: str | None = None
    if params.breakdown_by is not None:
        breakdown_data, breakdown_error = _compute_segment_breakdown(
            df=df,
            breakdown_by=params.breakdown_by,
            target_col=params.target_col,
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba if _is_classification(y_true) else None,
            is_classification=_is_classification(y_true),
            configured_metric=configured_metric,
            max_cardinality=params.max_breakdown_cardinality,
        )
        if breakdown_data is not None:
            metrics["breakdown_by_" + params.breakdown_by] = breakdown_data

    await ledger.put("metrics", metrics)
    # Mark the configured target metric as "computed at least once" the
    # moment calc_metrics returns a real value for it. summary.json
    # reads this flag back out so reviewers can tell, at a glance,
    # whether the run ever evaluated the metric the user asked for:
    # vs. silently falling back to a default. The 2026-05-17 F1 run
    # exposed the failure mode: --metric roc_auc was set but the
    # report-metric pipeline doesn't compute roc_auc, so every
    # calc_metrics call showed "Target metric (roc_auc): N/A" and
    # summary.json's "target_metric: accuracy" gave no indication that
    # the configured metric had never landed.
    if (
        configured_metric
        and configured_metric in metrics
        and isinstance(
            metrics[configured_metric],
            (int, float),
        )
    ):
        await ledger.put("_target_metric_ever_computed", True)
    lines = ["Metrics:"]
    for k, v in metrics.items():
        # Skip nested-dict entries, they're formatted separately
        # below (per_class_recall, breakdown_by_*).
        if not isinstance(v, (int, float)):
            continue
        marker = " ← TARGET" if configured_metric and k == configured_metric else ""
        lines.append(f"  {k}: {v:.4f}{marker}")
    if configured_metric:
        lines.append(
            f"\nTarget metric ({configured_metric}): {metrics.get(configured_metric, 'N/A')}"
        )
    # Per-class recall breakdown (classification only)
    if "per_class_recall" in metrics:
        lines.append("\nPer-class recall:")
        min_recall = 1.0
        min_cls = ""
        for cls_name, info in metrics["per_class_recall"].items():
            lines.append(
                f"  {cls_name}: {info['recall']:.4f}  ({info['count']} samples, {info['pct']}%)"
            )
            if info["recall"] < min_recall:
                min_recall = info["recall"]
                min_cls = cls_name
        if min_cls:
            lines.append(f"\nBottleneck class: {min_cls} (recall {min_recall:.4f})")

    # Per-segment breakdown, surface the table + the regime-divergence
    # warning. Per-group field shape depends on task: binary shows
    # pos_rate; multiclass shows class_rates; regression shows
    # target_mean ± target_std. See _compute_segment_breakdown for the
    # divergence criterion applied per task shape.
    if breakdown_error:
        lines.append(f"\nbreakdown_by error: {breakdown_error}")
    elif breakdown_data is not None:
        lines.append(f"\nPer-{params.breakdown_by} breakdown:")
        metric_label = breakdown_data.get("metric_name", "score")
        task_shape = breakdown_data.get("task_shape", "binary")
        flagged: list[str] = []
        for group_key, info in breakdown_data["groups"].items():
            score_str = (
                f"{info['score']:.4f}"
                if isinstance(info.get("score"), (int, float))
                else str(info.get("score", "N/A"))
            )
            extras = _render_breakdown_extras(info, task_shape)
            if info.get("regime_flag"):
                extras.append("⚠ regime divergence")
                flagged.append(str(group_key))
            extras_str = "  " + " ".join(extras) if extras else ""
            lines.append(
                f"  {group_key}: {metric_label}={score_str}  (n={info['count']}){extras_str}"
            )
        if flagged:
            lines.append(
                f"\n⚠ Regime divergence flagged on {params.breakdown_by} "
                f"value(s) {flagged}: "
                f"{_regime_divergence_explainer(task_shape)} "
                f"Model may be using {params.breakdown_by} as a regime "
                f"indicator, masking poor performance on this slice in "
                f"the overall metric. Either build an explicit indicator "
                f"feature for the slice or stratify modelling by "
                f"{params.breakdown_by}."
            )

    flat_metrics = {k: round(v, 6) for k, v in metrics.items() if isinstance(v, (int, float))}
    return ToolResult(
        message="\n".join(lines),
        metrics=flat_metrics,
    )


# Divergence threshold for breakdown_by. A slice whose target
# distribution diverges from the overall distribution by more than
# this factor is almost certainly being used by the model as a
# regime indicator, the overall metric will look fine while the
# slice itself collapses. For binary classification the divergence
# is the positive-class-rate ratio; for multiclass it's the max
# per-class rate ratio; for regression it's a 2σ standardized mean
# shift (a different unit, kept on the regression branch). The 5×
# threshold catches the s6e5 2023 anomaly (1 % pit rate vs ~28 %
# elsewhere, overall/group ≈ 28×) while leaving ordinary class
# imbalance (2-3×) below the radar.
_REGIME_DIVERGENCE_THRESHOLD = 5.0
# Standardized mean-shift threshold for regression segments.
# A segment whose target mean is more than this many σ away from
# the overall mean is the regression analogue of a regime year.
_REGRESSION_MEAN_SHIFT_THRESHOLD_SIGMA = 2.0


def _compute_segment_breakdown(
    df: pd.DataFrame,
    breakdown_by: str,
    target_col: str,
    y_true: Any,
    y_pred: Any,
    y_proba: Any,
    is_classification: bool,
    configured_metric: str | None,
    max_cardinality: int = 50,
) -> tuple[dict[str, Any] | None, str | None]:
    """Compute per-segment metric + distribution-divergence breakdown.

    Returns ``(breakdown_dict, None)`` on success, or
    ``(None, error_str)`` on a recoverable error (column missing,
    breakdown is the target itself, etc.). The caller surfaces the
    error in the result message but lets the rest of the metrics
    output proceed normally.

    Per-group fields, by task shape:

    * **Binary classification**: ``count``, ``score``, ``pos_rate``,
      ``regime_flag`` (set when pos-rate ratio vs overall exceeds the
      threshold in either direction).
    * **Multiclass classification**: ``count``, ``score``,
      ``class_rates`` (dict {label: rate}), ``regime_flag`` (set when
      the maximum per-class rate ratio vs overall exceeds the
      threshold).
    * **Regression**: ``count``, ``score``, ``target_mean``,
      ``target_std``, ``regime_flag`` (set when the standardized
      mean shift exceeds the σ threshold).

    NaN values in the breakdown column are silently excluded:
    grouping by NaN doesn't have a sensible interpretation.
    """
    import numpy as np

    if breakdown_by not in df.columns:
        return None, (f"column {breakdown_by!r} not in test_data. Available: {list(df.columns)}")
    if breakdown_by == target_col:
        return None, (
            f"breakdown_by={breakdown_by!r} matches the target column, "
            f"that's the per-class breakdown which is already in the output."
        )

    seg = df[breakdown_by]
    n_unique = seg.nunique(dropna=False)
    if n_unique > max_cardinality:
        # Pragmatic cap. Per-segment breakdown on a high-cardinality
        # column (a Driver ID, an interaction term, …) emits an
        # uninformative wall of one-row entries. Caller can raise
        # max_cardinality explicitly if the fine-grained breakdown
        # is genuinely what they want.
        return None, (
            f"breakdown_by={breakdown_by!r} has {n_unique} unique values, "
            f"capped at {max_cardinality}. Pick a lower-cardinality column, "
            f"coerce to a bucketed dtype, or raise max_breakdown_cardinality "
            f"if the fine-grained breakdown is intentional."
        )

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_proba_arr = np.asarray(y_proba) if y_proba is not None else None
    seg_arr = seg.to_numpy()

    metric_name, score_fn = _pick_breakdown_metric(
        configured_metric,
        is_classification,
    )

    # Pre-compute overall distribution statistics, used per-group to
    # produce the regime-divergence flag, in a task-shape-aware way.
    overall_stats = _overall_distribution_stats(y_true_arr, is_classification)

    groups: dict[str, dict[str, Any]] = {}
    # Sorted iteration for deterministic output. Wrap in try/except so
    # mixed-dtype object columns (rare; pandas usually coerces) don't
    # crash the whole call.
    try:
        sorted_vals = sorted(np.unique(seg_arr).tolist())
    except TypeError:
        sorted_vals = list(np.unique(seg_arr).tolist())
    for group_val in sorted_vals:
        # NaN guard: numpy treats NaN != NaN so the mask collapses to
        # all-False, producing an empty group we skip below.
        if isinstance(group_val, float) and np.isnan(group_val):
            continue
        mask = seg_arr == group_val
        n_g = int(mask.sum())
        if n_g == 0:
            continue
        info: dict[str, Any] = {"count": n_g}

        _attach_distribution_fields(
            info=info,
            y_true_g=y_true_arr[mask],
            overall_stats=overall_stats,
            is_classification=is_classification,
            y_true_rest=y_true_arr[~mask] if not is_classification else None,
        )

        try:
            info["score"] = float(
                score_fn(
                    y_true_arr[mask],
                    y_pred_arr[mask],
                    y_proba_arr[mask] if y_proba_arr is not None else None,
                ),
            )
        except Exception:
            # Single-class slice, degenerate split, etc., record the
            # group with N/A score rather than failing the whole call.
            info["score"] = "N/A"

        groups[str(group_val)] = info

    payload: dict[str, Any] = {
        "metric_name": metric_name,
        "groups": groups,
        "task_shape": overall_stats["task_shape"],
    }
    # Forward task-relevant overall statistics so consumers (or
    # downstream rendering / artifact code) don't have to recompute.
    if "overall_pos_rate" in overall_stats:
        payload["overall_pos_rate"] = overall_stats["overall_pos_rate"]
    if "overall_class_rates" in overall_stats:
        payload["overall_class_rates"] = overall_stats["overall_class_rates"]
    if "overall_target_mean" in overall_stats:
        payload["overall_target_mean"] = overall_stats["overall_target_mean"]
        payload["overall_target_std"] = overall_stats["overall_target_std"]
    return payload, None


def _overall_distribution_stats(
    y_true_arr: Any,
    is_classification: bool,
) -> dict[str, Any]:
    """Compute the overall distribution stats used for per-group divergence.

    Branches by task shape so the per-group code can apply the right
    divergence rule without re-deriving the task type.
    """
    import numpy as np

    stats: dict[str, Any] = {}
    if not is_classification:
        stats["task_shape"] = "regression"
        if len(y_true_arr) > 0:
            stats["overall_target_mean"] = float(np.mean(y_true_arr))
            stats["overall_target_std"] = float(np.std(y_true_arr))
        else:
            stats["overall_target_mean"] = None
            stats["overall_target_std"] = None
        return stats

    classes, counts = np.unique(y_true_arr, return_counts=True)
    n = int(counts.sum()) if len(counts) else 0
    rates = {
        c: (int(cnt), float(cnt) / n if n > 0 else 0.0)
        for c, cnt in zip(classes.tolist(), counts.tolist(), strict=True)
    }
    n_classes = len(rates)
    if n_classes <= 2:
        stats["task_shape"] = "binary"
        # Treat the max label as positive (matches {0,1} / {False,True}
        # convention). overall_pos_rate is the share of the max-label
        # rows.
        if n_classes == 0:
            stats["overall_pos_rate"] = 0.0
        else:
            pos_label = max(rates.keys())
            stats["overall_pos_rate"] = rates[pos_label][1]
            stats["_binary_pos_label"] = pos_label
    else:
        stats["task_shape"] = "multiclass"
        # {label: rate} dict, used both for output and for per-group
        # max-ratio divergence.
        stats["overall_class_rates"] = {c: r for c, (_, r) in rates.items()}
    return stats


def _attach_distribution_fields(
    info: dict[str, Any],
    y_true_g: Any,
    overall_stats: dict[str, Any],
    is_classification: bool,
    y_true_rest: Any = None,
) -> None:
    """Compute distribution fields + regime_flag for one group.

    Mutates ``info`` in place. The mutation pattern lets the call site
    bail out cheaply (just attach what's relevant for this task shape)
    without nested if/elif/else around the surrounding score-computation
    block. ``y_true_rest`` is required for regression to compute
    Cohen's d against the complement of this segment.
    """
    import numpy as np

    task = overall_stats["task_shape"]
    n_g = len(y_true_g)
    if n_g == 0:
        return

    if task == "binary":
        overall_pos_rate = overall_stats.get("overall_pos_rate")
        pos_label = overall_stats.get("_binary_pos_label")
        pos_rate_g = float(np.mean(y_true_g == pos_label)) if pos_label is not None else 0.0
        info["pos_rate"] = pos_rate_g
        info["regime_flag"] = _binary_regime_flag(
            pos_rate_g=pos_rate_g,
            overall_pos_rate=overall_pos_rate,
        )
    elif task == "multiclass":
        overall_rates = overall_stats.get("overall_class_rates") or {}
        rates_g: dict[Any, float] = {}
        for c in overall_rates:
            rates_g[c] = float(np.mean(y_true_g == c))
        info["class_rates"] = {str(c): r for c, r in rates_g.items()}
        info["regime_flag"] = _multiclass_regime_flag(
            rates_g=rates_g,
            overall_rates=overall_rates,
        )
    else:  # regression
        mean_g = float(np.mean(y_true_g))
        std_g = float(np.std(y_true_g))
        info["target_mean"] = mean_g
        info["target_std"] = std_g
        if y_true_rest is None or len(y_true_rest) < 2:
            # No "rest" slice to compare against (helper called in
            # isolation, e.g. in unit tests). Don't flag.
            info["regime_flag"] = False
        else:
            info["regime_flag"] = _regression_regime_flag(
                y_true_g=y_true_g,
                y_true_rest=y_true_rest,
            )


def _binary_regime_flag(
    pos_rate_g: float,
    overall_pos_rate: float | None,
) -> bool:
    """True when the segment's positive-class rate diverges from overall."""
    if overall_pos_rate is None or overall_pos_rate < 0.001:
        # Overall too rare to compare meaningfully; can't flag.
        return False
    if pos_rate_g <= 0.0:
        # Slice has zero positives but overall has some, that IS
        # regime divergence (infinite ratio).
        return True
    ratio = max(pos_rate_g / overall_pos_rate, overall_pos_rate / pos_rate_g)
    return ratio > _REGIME_DIVERGENCE_THRESHOLD


def _multiclass_regime_flag(
    rates_g: dict[Any, float],
    overall_rates: dict[Any, float],
) -> bool:
    """True when ANY class's per-segment rate diverges from overall by >5×.

    Generalises the binary case by taking the maximum per-class
    divergence. Class rates that are too rare in the overall (<0.001)
    are skipped, they're noise-dominated.
    """
    for c, overall_r in overall_rates.items():
        if overall_r < 0.001:
            continue
        seg_r = rates_g.get(c, 0.0)
        if seg_r <= 0.0:
            # Class absent from this segment but present overall:
            # treat as divergent (mirrors the binary zero-positives
            # case).
            return True
        ratio = max(seg_r / overall_r, overall_r / seg_r)
        if ratio > _REGIME_DIVERGENCE_THRESHOLD:
            return True
    return False


def _regression_regime_flag(
    y_true_g: Any,
    y_true_rest: Any,
) -> bool:
    """True when this segment's target distribution diverges from the rest.

    Uses Cohen's d (standardized mean difference, pooled std). A pure
    z-against-overall would underflag in the high-variance bimodal
    case the flag is designed to catch: the OVERALL std is inflated by
    the shift itself, so a holiday-week segment with mean 10× the
    overall might still come in at only ~1.4σ. Cohen's d takes the
    pooled within-segment spread as the reference, which stays small
    when the within-segment variance is small, the right signal.

    The 2.0 threshold corresponds to a "very large" effect size by
    Cohen's conventions and matches the regime intuition: the segment
    and the rest of the data look like they're from different
    populations.
    """
    import numpy as np

    if len(y_true_g) < 2 or len(y_true_rest) < 2:
        return False
    mean_g = float(np.mean(y_true_g))
    mean_r = float(np.mean(y_true_rest))
    var_g = float(np.var(y_true_g, ddof=1))
    var_r = float(np.var(y_true_rest, ddof=1))
    pooled_var = (var_g + var_r) / 2.0
    if pooled_var < 1e-12:
        # Both populations are degenerate (zero variance). Treat any
        # mean shift as divergent, the model would have to memorise
        # the segment label to reproduce it.
        return abs(mean_g - mean_r) > 1e-9
    pooled_std = pooled_var**0.5
    cohens_d = abs(mean_g - mean_r) / pooled_std
    return cohens_d > _REGRESSION_MEAN_SHIFT_THRESHOLD_SIGMA  # type: ignore[no-any-return]  # a numpy comparison is a numpy bool


def _render_breakdown_extras(info: dict[str, Any], task_shape: str) -> list[str]:
    """Render the task-specific extras column for a per-segment row.

    Returned strings get joined with spaces and tacked onto the
    summary line, keeps the line builder small.
    """
    extras: list[str] = []
    if task_shape == "binary":
        if "pos_rate" in info:
            extras.append(f"pos_rate={info['pos_rate']:.4f}")
    elif task_shape == "multiclass":
        rates = info.get("class_rates") or {}
        # Sort by class label for deterministic order; truncate to top
        # 4 classes by share so a 10-class problem doesn't blow up
        # each row.
        top = sorted(rates.items(), key=lambda kv: -kv[1])[:4]
        rate_str = ", ".join(f"{k}:{v:.2f}" for k, v in top)
        if rate_str:
            extras.append(f"class_rates=[{rate_str}]")
    elif task_shape == "regression" and "target_mean" in info:
        extras.append(
            f"target_mean={info['target_mean']:.4f}±{info.get('target_std', 0.0):.4f}",
        )
    return extras


def _regime_divergence_explainer(task_shape: str) -> str:
    """Per-task-shape explanation appended to the regime-flag warning."""
    if task_shape == "binary":
        return "positive-class rate diverges from overall by >5×."
    if task_shape == "multiclass":
        return "at least one per-class rate diverges from overall by >5×."
    if task_shape == "regression":
        return "target mean diverges from overall by more than 2σ."
    return "target distribution diverges from overall."


def _pick_breakdown_metric(
    configured_metric: str | None,
    is_classification: bool,
) -> tuple[str, Any]:
    """Pick a per-segment metric function matching the configured target.

    Falls back to ``balanced_accuracy`` for classification (works on
    single-class slices where roc_auc can't) and ``rmse`` for regression.
    """
    from sklearn.metrics import (
        balanced_accuracy_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        roc_auc_score,
    )

    if is_classification:
        if configured_metric == "roc_auc":

            def _auc(yt: Any, _yp: Any, ypr: Any) -> float:
                if ypr is None:
                    msg = "roc_auc requires predict_proba on this slice"
                    raise ValueError(msg)
                if ypr.ndim == 2 and ypr.shape[1] == 2:
                    return float(roc_auc_score(yt, ypr[:, 1]))
                return float(
                    roc_auc_score(
                        yt,
                        ypr,
                        multi_class="ovr",
                        average="weighted",
                    ),
                )

            return "roc_auc", _auc

        return "balanced_accuracy", (lambda yt, yp, _ypr: float(balanced_accuracy_score(yt, yp)))

    if configured_metric == "rmse":
        return "rmse", (lambda yt, yp, _ypr: float(mean_squared_error(yt, yp) ** 0.5))
    if configured_metric == "r2":
        return "r2", (lambda yt, yp, _ypr: float(r2_score(yt, yp)))
    if configured_metric == "mae":
        return "mae", (lambda yt, yp, _ypr: float(mean_absolute_error(yt, yp)))
    return "rmse", (lambda yt, yp, _ypr: float(mean_squared_error(yt, yp) ** 0.5))


def _downsample_curve(
    xs: Any,
    ys: Any,
    thresholds: Any,
    max_points: int,
) -> tuple[list[float], list[float], list[float]]:
    """Uniformly subsample three parallel arrays to at most max_points.

    ROC and PR curves from sklearn return one point per unique
    threshold, on a 100k-row test set that can be tens of thousands
    of points, which is wasteful for the ledger artifact and the
    summary message. Pick evenly-spaced indices; always keep the first
    and last point so the curve endpoints survive the downsample.
    """
    import numpy as np

    xs_a = np.asarray(xs, dtype=float)
    ys_a = np.asarray(ys, dtype=float)
    thr_a = np.asarray(thresholds, dtype=float)
    n = len(xs_a)
    if n <= max_points:
        return xs_a.tolist(), ys_a.tolist(), thr_a.tolist()
    idx = np.linspace(0, n - 1, max_points).round().astype(int)
    idx = np.unique(idx)  # de-dup at endpoints
    return (
        xs_a[idx].tolist(),
        ys_a[idx].tolist(),
        thr_a[idx].tolist(),
    )


def _classification_eval_report(
    y_true: Any,
    y_pred: Any,
    y_proba: Any,
    max_curve_points: int,
    calibration_n_bins: int,
) -> tuple[dict[str, Any], list[str]]:
    """Build the structured artifact + human-readable summary lines
    for a classification evaluation report."""
    import numpy as np
    from sklearn import metrics as skm

    classes = sorted(set(np.asarray(y_true).tolist()))
    n_classes = len(classes)
    is_binary = n_classes == 2

    report: dict[str, Any] = {
        "task": "classification",
        "n_samples": len(y_true),
        "classes": classes,
    }
    lines: list[str] = ["Evaluation report (classification)"]
    lines.append(f"  test samples: {len(y_true):,}, classes: {classes}")

    # Confusion matrix, sklearn returns row=true, col=pred.
    cm = skm.confusion_matrix(y_true, y_pred, labels=classes)
    report["confusion_matrix"] = cm.tolist()
    lines.append("\nConfusion matrix (rows=true, cols=pred):")
    header_cells = [f"pred {c}" for c in classes]
    lines.append("  " + " " * 10 + " ".join(f"{h:>10}" for h in header_cells))
    for i, c in enumerate(classes):
        row = cm[i].tolist()
        lines.append(
            f"  true {c!s:<6} " + " ".join(f"{v:>10}" for v in row),
        )

    # Per-class precision/recall/F1/support, sklearn's classification_report
    # in dict form gives us everything cleanly.
    cls_report = skm.classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class: dict[str, dict[str, float]] = {}
    for cls_val in classes:
        # classification_report keys class labels as strings.
        d = cls_report[str(cls_val)]
        per_class[str(cls_val)] = {
            "precision": float(d["precision"]),
            "recall": float(d["recall"]),
            "f1": float(d["f1-score"]),
            "support": int(d["support"]),
        }
    report["per_class"] = per_class
    if "macro avg" in cls_report:
        report["macro_avg"] = {
            "precision": float(cls_report["macro avg"]["precision"]),
            "recall": float(cls_report["macro avg"]["recall"]),
            "f1": float(cls_report["macro avg"]["f1-score"]),
        }
    if "weighted avg" in cls_report:
        report["weighted_avg"] = {
            "precision": float(cls_report["weighted avg"]["precision"]),
            "recall": float(cls_report["weighted avg"]["recall"]),
            "f1": float(cls_report["weighted avg"]["f1-score"]),
        }

    lines.append("\nPer-class breakdown:")
    lines.append("  class    precision   recall      f1       support")
    for cls_val in classes:
        s = per_class[str(cls_val)]
        lines.append(
            f"  {cls_val!s:<8} {s['precision']:>8.4f}   {s['recall']:>8.4f}  "
            f"{s['f1']:>8.4f}  {s['support']:>8d}"
        )
    if "macro_avg" in report:
        m = report["macro_avg"]
        lines.append(
            f"  {'macro':<8} {m['precision']:>8.4f}   {m['recall']:>8.4f}  {m['f1']:>8.4f}"
        )

    # ROC + PR curves require probabilities.
    if y_proba is None:
        lines.append(
            "\nROC/PR curves: skipped (model has no predict_proba). "
            "ROC and PR are rank-based metrics; without probability scores "
            "they're not meaningful."
        )
        report["roc_curve"] = None
        report["pr_curve"] = None
        report["calibration_curve"] = None
        return report, lines

    y_proba_arr = np.asarray(y_proba)
    if is_binary and y_proba_arr.ndim == 2 and y_proba_arr.shape[1] == 2:
        pos_score = y_proba_arr[:, 1]
        fpr, tpr, roc_thr = skm.roc_curve(y_true, pos_score)
        roc_fpr, roc_tpr, roc_thr_pts = _downsample_curve(
            fpr,
            tpr,
            roc_thr,
            max_curve_points,
        )
        roc_auc = float(skm.roc_auc_score(y_true, pos_score))
        report["roc_curve"] = {
            "fpr": roc_fpr,
            "tpr": roc_tpr,
            "thresholds": roc_thr_pts,
            "auc": roc_auc,
        }
        prec, rec, pr_thr = skm.precision_recall_curve(y_true, pos_score)
        # precision_recall_curve returns one fewer threshold than
        # precision/recall, pad with NaN at the end so the three
        # arrays line up.
        pr_thr_padded = [*pr_thr, float("nan")]
        pr_prec, pr_rec, pr_thr_pts = _downsample_curve(
            prec,
            rec,
            pr_thr_padded,
            max_curve_points,
        )
        avg_prec = float(skm.average_precision_score(y_true, pos_score))
        report["pr_curve"] = {
            "precision": pr_prec,
            "recall": pr_rec,
            "thresholds": pr_thr_pts,
            "average_precision": avg_prec,
        }
        lines.append(f"\nROC AUC: {roc_auc:.4f}  |  PR average precision: {avg_prec:.4f}")
        lines.append(
            f"  curves downsampled to <={max_curve_points} points; "
            f"full arrays live in ledger key 'eval_report'"
        )

        # Calibration: expected vs observed positive rate per bin.
        from sklearn.calibration import calibration_curve

        try:
            obs, expected = calibration_curve(
                y_true,
                pos_score,
                n_bins=calibration_n_bins,
                strategy="uniform",
            )
            report["calibration_curve"] = {
                "expected": [float(v) for v in expected],
                "observed": [float(v) for v in obs],
                "n_bins": calibration_n_bins,
            }
            # Brier score = mean squared deviation; lower = better-calibrated.
            brier = float(skm.brier_score_loss(y_true, pos_score))
            report["brier_score"] = brier
            lines.append(
                f"  calibration: Brier score {brier:.4f} "
                f"({calibration_n_bins} bins, lower is better)"
            )
        except Exception:
            logger.debug("calibration_curve failed", exc_info=True)
            report["calibration_curve"] = None
    else:
        # Multiclass, emit per-class one-vs-rest ROC + PR.
        roc_per_class: dict[str, dict[str, Any]] = {}
        pr_per_class: dict[str, dict[str, Any]] = {}
        for cls_idx, cls_val in enumerate(classes):
            y_binary = (np.asarray(y_true) == cls_val).astype(int)
            if y_proba_arr.ndim == 2 and y_proba_arr.shape[1] > cls_idx:
                score = y_proba_arr[:, cls_idx]
            else:
                continue
            try:
                fpr, tpr, roc_thr = skm.roc_curve(y_binary, score)
                roc_fpr, roc_tpr, roc_thr_pts = _downsample_curve(
                    fpr,
                    tpr,
                    roc_thr,
                    max_curve_points,
                )
                roc_per_class[str(cls_val)] = {
                    "fpr": roc_fpr,
                    "tpr": roc_tpr,
                    "thresholds": roc_thr_pts,
                    "auc": float(skm.roc_auc_score(y_binary, score)),
                }
                prec, rec, pr_thr = skm.precision_recall_curve(y_binary, score)
                pr_thr_padded = [*pr_thr, float("nan")]
                pr_prec, pr_rec, pr_thr_pts = _downsample_curve(
                    prec,
                    rec,
                    pr_thr_padded,
                    max_curve_points,
                )
                pr_per_class[str(cls_val)] = {
                    "precision": pr_prec,
                    "recall": pr_rec,
                    "thresholds": pr_thr_pts,
                    "average_precision": float(
                        skm.average_precision_score(y_binary, score),
                    ),
                }
            except Exception:
                logger.debug(
                    "per-class curve failed for class %s",
                    cls_val,
                    exc_info=True,
                )
        report["roc_curve"] = {"per_class": roc_per_class}
        report["pr_curve"] = {"per_class": pr_per_class}
        # Calibration on multiclass is messy, skip rather than mislead.
        report["calibration_curve"] = None
        if roc_per_class:
            mean_auc = sum(v["auc"] for v in roc_per_class.values()) / len(roc_per_class)
            lines.append(f"\nROC AUC (one-vs-rest, mean across classes): {mean_auc:.4f}")
            lines.append("  per-class ROC/PR curves stored in ledger key 'eval_report'")

    return report, lines


def _regression_eval_report(
    y_true: Any,
    y_pred: Any,
) -> tuple[dict[str, Any], list[str]]:
    """Build the structured artifact + human-readable summary lines
    for a regression evaluation report."""
    import numpy as np
    from scipy import stats as scistats
    from sklearn import metrics as skm

    y_true_a = np.asarray(y_true, dtype=float)
    y_pred_a = np.asarray(y_pred, dtype=float)
    residuals = y_pred_a - y_true_a
    abs_residuals = np.abs(residuals)

    report: dict[str, Any] = {
        "task": "regression",
        "n_samples": len(y_true_a),
        "rmse": float(np.sqrt(skm.mean_squared_error(y_true_a, y_pred_a))),
        "mae": float(skm.mean_absolute_error(y_true_a, y_pred_a)),
        "r2": float(skm.r2_score(y_true_a, y_pred_a)),
        "residuals": {
            "mean": float(residuals.mean()),
            "std": float(residuals.std(ddof=1)) if len(residuals) > 1 else 0.0,
            "skew": float(scistats.skew(residuals, bias=False)) if len(residuals) > 2 else 0.0,
            "kurtosis": float(scistats.kurtosis(residuals, bias=False))
            if len(residuals) > 3
            else 0.0,
        },
        "abs_residual_quartiles": {
            "p25": float(np.quantile(abs_residuals, 0.25)),
            "p50": float(np.quantile(abs_residuals, 0.50)),
            "p75": float(np.quantile(abs_residuals, 0.75)),
            "p95": float(np.quantile(abs_residuals, 0.95)),
            "p99": float(np.quantile(abs_residuals, 0.99)),
        },
    }

    # Quantile-quantile calibration: expected (predicted) quantile vs
    # observed (actual) quantile at fixed probability points.
    probs = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    qq_expected = [float(np.quantile(y_pred_a, p)) for p in probs]
    qq_observed = [float(np.quantile(y_true_a, p)) for p in probs]
    report["calibration_qq"] = {
        "probabilities": probs,
        "expected": qq_expected,  # from predictions
        "observed": qq_observed,  # from actuals
    }

    lines: list[str] = ["Evaluation report (regression)"]
    lines.append(f"  test samples: {len(y_true_a):,}")
    lines.append(f"  rmse: {report['rmse']:.4f}  mae: {report['mae']:.4f}  r2: {report['r2']:.4f}")
    r = report["residuals"]
    lines.append(
        f"\nResiduals (pred - actual):"
        f"\n  mean={r['mean']:.4f}  std={r['std']:.4f}  "
        f"skew={r['skew']:.4f}  kurtosis={r['kurtosis']:.4f}"
    )
    if abs(r["mean"]) > 0.05 * r["std"]:
        lines.append(
            "  ⚠️ residual mean is non-trivially nonzero, predictions are "
            "biased relative to the target."
        )
    aq = report["abs_residual_quartiles"]
    lines.append(
        f"\nAbsolute-residual quantiles:"
        f"\n  p25={aq['p25']:.4f}  p50={aq['p50']:.4f}  "
        f"p75={aq['p75']:.4f}  p95={aq['p95']:.4f}  p99={aq['p99']:.4f}"
    )
    lines.append("\nQuantile-quantile calibration (predicted vs actual):")
    lines.append("  prob   predicted     actual")
    for p, e, o in zip(probs, qq_expected, qq_observed, strict=True):
        lines.append(f"  {p:>4.2f}   {e:>10.4f}  {o:>10.4f}")
    return report, lines


async def eval_report(ledger: Ledger, params: EvalReportParams) -> ToolResult:
    """One-call diagnostic dump for the Evaluation phase.

    Classification: confusion matrix + per-class precision/recall/F1 +
    ROC and PR curve points + binary calibration curve (when
    applicable). Regression: residual stats + absolute-residual
    quartiles + quantile-quantile calibration.

    The structured artifact is written to ledger key ``eval_report``;
    the result message is a human-readable summary the Specialist
    quotes in its transition reasoning.
    """
    from governor_ds_tools.tools._helpers import (
        prepare_tree_features,
        reject_if_best_model_stale,
    )

    stale_err = await reject_if_best_model_stale(ledger, params.model, "eval_report")
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    existing_keys = set(await ledger.list_keys())
    if params.test_data not in existing_keys:
        return ToolResult(
            message=(
                f"Error: test_data={params.test_data!r} not found in the "
                f"ledger. Fit a model first so a held-out 'test_data' "
                f"split is stored, or load an explicit evaluation set "
                f"under a ledger key."
            ),
        )

    model = await ledger.get(params.model)

    if _is_logit_stack_bundle(model):
        result = await _eval_logit_stack(
            ledger,
            model,
            params,
        )
        if result is not None:
            return result
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a logit_stack bundle but the base "
                f"models could not be evaluated on '{params.test_data}'. "
                f"Use a concrete base-model key instead (e.g. 'model_lightgbm', "
                f"'model_catboost') for eval_report."
            ),
        )

    if _is_hill_climb_bundle(model):
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a hill_climb_ensemble bundle "
                f"(weighted blend over pre-computed OOF arrays). It cannot "
                f"predict on raw features. Its holdout score was reported "
                f"when it was built."
            ),
        )

    if _is_rank_average_bundle(model):
        return ToolResult(
            message=(
                f"Error: '{params.model}' is a rank_average_ensembles bundle "
                f"(rank average over pre-computed ensemble outputs). It "
                f"cannot predict on raw features, and its outputs are ranks, "
                f"not probabilities. Its holdout score was reported when it "
                f"was built; for submission use "
                f"generate_submission(predictions='rank_average_pred')."
            ),
        )

    df: pd.DataFrame = await ledger.get(params.test_data)
    if params.target_col not in df.columns:
        return ToolResult(
            message=(
                f"Error: target column {params.target_col!r} not in "
                f"test_data. Available: {list(df.columns)}"
            ),
        )
    y_true = df[params.target_col]
    feature_cols, _dropped, _has_cat = prepare_tree_features(
        df,
        {params.target_col},
        caller="eval_report",
    )
    x = df[feature_cols]

    if not (_is_stacking_bundle(model) or _is_seed_ensemble(model)):
        schema_err = _check_feature_schema(model, feature_cols, "eval_report")
        if schema_err is not None:
            return ToolResult(message=schema_err)

    if _is_stacking_bundle(model):
        y_pred = _predict_stacking_bundle(model, x)
    elif _is_seed_ensemble(model):
        y_pred = _predict_seed_ensemble(model, x)
    else:
        y_pred = model.predict(x)

    if _is_classification(y_true):
        y_proba: Any = None
        if _is_stacking_bundle(model):
            try:
                y_proba = _predict_stacking_bundle_proba(model, x)
            except Exception:
                logger.debug("stacking predict_proba failed", exc_info=True)
                y_proba = None
        elif _is_seed_ensemble(model):
            try:
                y_proba = _predict_seed_ensemble_proba(model, x)
            except Exception:
                logger.debug("seed-ensemble predict_proba failed", exc_info=True)
                y_proba = None
        else:
            predict_proba = getattr(model, "predict_proba", None)
            if callable(predict_proba):
                try:
                    y_proba = predict_proba(x)
                except Exception:
                    y_proba = None
        report, lines = _classification_eval_report(
            y_true,
            y_pred,
            y_proba,
            max_curve_points=params.max_curve_points,
            calibration_n_bins=params.calibration_n_bins,
        )
    else:
        report, lines = _regression_eval_report(y_true, y_pred)

    await ledger.put("eval_report", report)
    return ToolResult(
        message="\n".join(lines),
    )


async def drop_low_importance_features(
    ledger: Ledger,
    params: DropLowImportanceFeaturesParams,
) -> ToolResult:
    """Drop features below an importance threshold (or keep only top-N) in place.

    Reads ``model.feature_importances_`` from the ledger, ranks features, and
    calls ``df.drop(...)`` on the dataset. Protected columns (including any the
    caller passes via ``protect`` and the target column if found on the model)
    are never dropped.
    """
    from governor_ds_tools.tools._helpers import reject_if_best_model_stale

    stale_err = await reject_if_best_model_stale(
        ledger,
        params.model,
        "drop_low_importance_features",
    )
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    model = await ledger.get(params.model)
    if not hasattr(model, "feature_importances_"):
        return ToolResult(
            message=(
                f"Error: {type(model).__name__} does not have "
                f"feature_importances_. Fit a tree model first."
            ),
        )

    df: pd.DataFrame = (await ledger.get(params.dataset)).copy()
    importances = list(model.feature_importances_)
    if hasattr(model, "feature_names_in_"):
        names = list(model.feature_names_in_)
    else:
        names = [f"feature_{i}" for i in range(len(importances))]

    if len(names) != len(importances):
        return ToolResult(
            message=(
                f"Error: model reports {len(importances)} importances but "
                f"{len(names)} feature names. Refusing to drop."
            ),
        )

    ranked = sorted(
        zip(names, importances, strict=True),
        key=lambda t: t[1],
        reverse=True,
    )
    protected = set(params.protect)

    if params.keep_top is not None:
        keep_n = max(0, params.keep_top)
        to_drop = [name for name, _ in ranked[keep_n:] if name not in protected]
        selection_note = f"keep_top={keep_n}"
    else:
        threshold = params.threshold if params.threshold is not None else 0.001
        to_drop = [name for name, imp in ranked if imp < threshold and name not in protected]
        selection_note = f"threshold={threshold}"

    # Only drop columns that actually exist on the dataset; silently ignore
    # any importance-named features that aren't columns (e.g. models trained
    # on a view of the df that's since been mutated).
    to_drop_present = [c for c in to_drop if c in df.columns]
    skipped = len(to_drop) - len(to_drop_present)
    df = df.drop(columns=to_drop_present, errors="ignore")
    await ledger.put(params.dataset, df)
    if to_drop_present:
        from governor_ds_tools.tools._helpers import (
            record_dataset_mutation,
        )

        # Record the resolved drop as plain ``drop_columns`` so a replay
        # doesn't need to refit a model just to recompute importance:
        # the tool's decision has already been made, the recipe just
        # needs the list.
        await record_dataset_mutation(
            ledger,
            "drop_columns",
            {"dataset": params.dataset, "columns": list(to_drop_present)},
            reason=(f"drop_low_importance_features removed {len(to_drop_present)} column(s)"),
        )

    msg_parts = [
        f"Dropped {len(to_drop_present)} low-importance features "
        f"({selection_note}). Remaining: {df.shape[1]} columns.",
    ]
    if skipped:
        msg_parts.append(
            f"Skipped {skipped} importance-ranked names that aren't on the dataset anymore.",
        )
    if len(to_drop_present) <= 20:
        msg_parts.append(f"Dropped: {to_drop_present}")
    else:
        msg_parts.append(
            f"Dropped (first 20 of {len(to_drop_present)}): {to_drop_present[:20]}",
        )

    return ToolResult(
        message=" ".join(msg_parts),
    )


async def feature_importance(ledger: Ledger, params: FeatureImportanceParams) -> ToolResult:
    """Extract feature importance from a trained tree model."""
    from governor_ds_tools.tools._helpers import reject_if_best_model_stale

    stale_err = await reject_if_best_model_stale(
        ledger,
        params.model,
        "feature_importance",
    )
    if stale_err:
        return ToolResult(message=stale_err, refusal_code=BEST_MODEL_STALE)

    model = await ledger.get(params.model)

    if not hasattr(model, "feature_importances_"):
        return ToolResult(
            message=f"Error: {type(model).__name__} does not have feature_importances_."
        )

    importances = model.feature_importances_
    if hasattr(model, "feature_names_in_"):
        names = list(model.feature_names_in_)
    else:
        names = [f"feature_{i}" for i in range(len(importances))]

    ranked = sorted(zip(names, importances, strict=True), key=lambda t: t[1], reverse=True)

    lines = [f"Feature Importance (top {params.top_n}):"]
    max_imp = ranked[0][1] if ranked else 1.0
    for name, imp in ranked[: params.top_n]:
        # Normalize bar length to max 50 chars so raw-gain importances don't explode output
        bar_len = int((imp / max_imp) * 50) if max_imp else 0
        bar = "\u2588" * bar_len
        lines.append(f"  {name:40s} {imp:.4f} {bar}")

    bottom = ranked[-5:] if len(ranked) > 5 else []
    if bottom:
        lines.append(f"\nLowest importance (bottom {len(bottom)}):")
        for name, imp in bottom:
            lines.append(f"  {name:40s} {imp:.4f}")

    return ToolResult(message="\n".join(lines))


# ---------------------------------------------------------------------------
# Submission CSV generation
# ---------------------------------------------------------------------------


async def generate_submission(
    ledger: Ledger,
    params: GenerateSubmissionParams,
) -> ToolResult:
    """Write a competition submission CSV from blended predictions."""
    from pathlib import Path

    import numpy as np

    try:
        preds = await ledger.get(params.predictions)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: predictions key {params.predictions!r} not found in "
                f"the ledger. Run logit_stack (or a fit_* tool with "
                f"unlabelled_test present) first."
            ),
        )

    try:
        id_df: pd.DataFrame = await ledger.get(params.id_source)
    except KeyError:
        return ToolResult(
            message=(
                f"Error: id_source {params.id_source!r} not found in the "
                f"ledger. The original test CSV must be loaded (check "
                f"--ignore-files doesn't exclude it)."
            ),
        )

    if not isinstance(id_df, pd.DataFrame):
        return ToolResult(  # type: ignore[unreachable]  # kept: the ledger may hold any object
            message=f"Error: {params.id_source!r} is not a DataFrame.",
        )

    if params.id_col not in id_df.columns:
        return ToolResult(
            message=(
                f"Error: id_col {params.id_col!r} not in {params.id_source!r}. "
                f"Columns: {list(id_df.columns)[:20]}"
            ),
        )

    preds_arr = np.asarray(preds)

    # For binary classification, predict_proba returns (n, 2), take
    # the positive-class column.
    if preds_arr.ndim == 2 and preds_arr.shape[1] == 2:
        pred_values = preds_arr[:, 1]
    elif preds_arr.ndim == 2 and preds_arr.shape[1] == 1:
        pred_values = preds_arr.ravel()
    else:
        pred_values = preds_arr.ravel()

    if len(pred_values) != len(id_df):
        return ToolResult(
            message=(
                f"Error: prediction array length ({len(pred_values)}) does not "
                f"match id_source row count ({len(id_df)}). The test set may "
                f"have been modified after concat_train_test."
            ),
        )

    submission = pd.DataFrame(
        {
            params.id_col: id_df[params.id_col].values,
            params.prediction_col: pred_values,
        }
    )

    try:
        results_dir = await ledger.get("_config_results_dir")
    except KeyError:
        results_dir = None
    out = Path(str(results_dir) if results_dir else ".") / params.output_path
    out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out, index=False)

    return ToolResult(
        message=(
            f"Submission written to {out}, {len(submission)} rows, "
            f"columns: [{params.id_col}, {params.prediction_col}]."
        ),
    )
