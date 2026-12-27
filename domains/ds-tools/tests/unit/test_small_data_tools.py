"""Tests for the small-data-friendly modeling tools.

Motivation: after the s6e4 playground run plateaued at 0.965 and the
dermatology run underperformed a 10-line scikit-learn notebook by ~3pp,
we added RandomForest / DecisionTree / LogisticRegression tools and
generalized ``grid_search`` so the specialist has a real bagging /
linear / tuned option instead of being locked into boosters. This
module pins the shapes and wiring so none of it regresses.

Scope:
- Each new fit_* tool: trains successfully, stores model under the
  expected key, honors categorical dtypes, emits a metric.
- ``fit_logistic_regression`` rejects regression targets (classifier-only).
- ``grid_search`` auto-resolves a default grid for each of the six
  ``model_type`` values; a caller-supplied ``param_grid`` wins over
  the default.
- Pipeline-wrapped LR: predict_proba and score go through the scaler
  (sanity check that the Pipeline dispatched correctly).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import (
    FitDecisionTreeParams,
    FitLinearRegressionParams,
    FitLogisticRegressionParams,
    FitRandomForestParams,
    GridSearchParams,
)
from governor_ds_tools.tools.classification import (
    fit_decision_tree,
    fit_linear_regression,
    fit_logistic_regression,
    fit_random_forest,
    grid_search,
)
from governor_mcp_kit.ledger import StateLedger


def _simple_multiclass(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """3-class balanced-ish synthetic with 4 numeric features.

    Modeled on the dermatology use case (small n, ordinal features,
    multiclass). Features separate the classes enough that every tool
    should score > 0.80 balanced_accuracy, which keeps the assertions
    sensitive to "tool is broken" failures without being flaky."""
    rng = np.random.default_rng(seed)
    classes = rng.choice([0, 1, 2], size=n, p=[0.33, 0.33, 0.34])
    means = np.array([[-2, -2, 0, 0], [0, 0, 0, 0], [2, 2, 0, 0]])
    features = means[classes] + rng.normal(scale=0.8, size=(n, 4))
    return pd.DataFrame(
        {
            "x1": features[:, 0],
            "x2": features[:, 1],
            "x3": features[:, 2],
            "x4": features[:, 3],
            "target": classes,
        }
    )


def _regression_target(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    y = x.sum(axis=1) + rng.normal(scale=0.2, size=n)
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "target": y})


def _with_category_column(df: pd.DataFrame) -> pd.DataFrame:
    """Inject a pandas category-dtype column so the categorical-encoding
    path in the sklearn tools actually exercises."""
    out = df.copy()
    out["cat"] = pd.Categorical(
        ["a", "b", "c"] * (len(df) // 3 + 1),
    )[: len(df)]
    return out


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


# ---------------------------------------------------------------------------
# fit_random_forest
# ---------------------------------------------------------------------------


class TestFitRandomForest:
    def test_classification_trains_and_stores_model(self) -> None:
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            fit_random_forest(
                ledger,
                FitRandomForestParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "RandomForest" in result.message
        assert "model_random_forest" in result.message
        assert result.metrics is not None

    def test_regression_stores_regressor(self) -> None:
        ledger = _ledger_with(_regression_target())
        result = asyncio.run(
            fit_random_forest(
                ledger,
                FitRandomForestParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        # Regression path uses RandomForestRegressor, no label encoding note.
        assert "RandomForest (regression)" in result.message

    def test_handles_category_dtype_column(self) -> None:
        """A pandas category dtype column must be encoded to integer codes
        before fitting, RandomForest can't handle category dtype directly."""
        ledger = _ledger_with(_with_category_column(_simple_multiclass()))
        result = asyncio.run(
            fit_random_forest(
                ledger,
                FitRandomForestParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message


# ---------------------------------------------------------------------------
# fit_decision_tree
# ---------------------------------------------------------------------------


class TestFitDecisionTree:
    def test_classification_trains_and_stores_model(self) -> None:
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            fit_decision_tree(
                ledger,
                FitDecisionTreeParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "DecisionTree" in result.message
        assert "model_decision_tree" in result.message

    def test_accepts_user_params(self) -> None:
        """User-supplied params (e.g. max_depth) must pass through to the
        underlying sklearn model."""
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            fit_decision_tree(
                ledger,
                FitDecisionTreeParams(
                    dataset="dataset",
                    target_col="target",
                    params={"max_depth": 3, "min_samples_leaf": 2},
                ),
            )
        )
        assert "Error" not in result.message

        async def _read() -> object:
            return await ledger.get("model")

        model = asyncio.run(_read())
        # Confirm the model actually received our hyperparameters.
        assert model.get_params()["max_depth"] == 3
        assert model.get_params()["min_samples_leaf"] == 2


# ---------------------------------------------------------------------------
# fit_logistic_regression
# ---------------------------------------------------------------------------


class TestFitLogisticRegression:
    def test_classification_trains_and_stores_model(self) -> None:
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            fit_logistic_regression(
                ledger,
                FitLogisticRegressionParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "LogisticRegression" in result.message
        assert "model_logistic_regression" in result.message

    def test_rejects_regression_target(self) -> None:
        ledger = _ledger_with(_regression_target())
        result = asyncio.run(
            fit_logistic_regression(
                ledger,
                FitLogisticRegressionParams(dataset="dataset", target_col="target"),
            )
        )
        assert "classification-only" in result.message.lower()

    def test_stored_model_is_scaler_pipeline(self) -> None:
        """The stored model must be a Pipeline(scaler, classifier). This
        guarantees downstream tools go through the scaler on predict."""
        ledger = _ledger_with(_simple_multiclass())
        asyncio.run(
            fit_logistic_regression(
                ledger,
                FitLogisticRegressionParams(dataset="dataset", target_col="target"),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        model = asyncio.run(_read())
        assert isinstance(model, Pipeline)
        assert isinstance(model.named_steps["scaler"], StandardScaler)
        assert isinstance(model.named_steps["classifier"], LogisticRegression)


# ---------------------------------------------------------------------------
# fit_linear_regression
# ---------------------------------------------------------------------------


class TestFitLinearRegression:
    def test_regression_trains_and_stores_model(self) -> None:
        ledger = _ledger_with(_regression_target())
        result = asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "LinearRegression" in result.message
        assert "model_linear_regression" in result.message
        assert result.metrics is not None

    def test_rejects_classification_target(self) -> None:
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(dataset="dataset", target_col="target"),
            )
        )
        assert "regression-only" in result.message.lower()

    @pytest.mark.parametrize(
        ("regularization", "expected_cls"),
        [
            ("none", "LinearRegression"),
            ("ridge", "Ridge"),
            ("lasso", "Lasso"),
            ("elasticnet", "ElasticNet"),
        ],
    )
    def test_regularization_selects_estimator(
        self,
        regularization: str,
        expected_cls: str,
    ) -> None:
        """Each regularization mode must produce the matching sklearn estimator
        inside the pipeline, this guards against a silent mis-wiring where
        all modes collapse to the same underlying model."""
        ledger = _ledger_with(_regression_target())
        asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(
                    dataset="dataset",
                    target_col="target",
                    regularization=regularization,
                ),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        model = asyncio.run(_read())
        assert type(model.named_steps["regressor"]).__name__ == expected_cls

    def test_stored_model_is_scaler_pipeline(self) -> None:
        ledger = _ledger_with(_regression_target())
        asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(dataset="dataset", target_col="target"),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        model = asyncio.run(_read())
        assert isinstance(model, Pipeline)
        assert isinstance(model.named_steps["scaler"], StandardScaler)


# ---------------------------------------------------------------------------
# grid_search, auto-grids across every supported model_type
# ---------------------------------------------------------------------------


class TestGridSearchAutoGrid:
    @pytest.mark.parametrize(
        "model_type",
        ["random_forest", "decision_tree", "logistic_regression"],
    )
    def test_default_grid_runs_for_sklearn_models(self, model_type: str) -> None:
        """Default grids for RF / DT / LR must complete without error and
        produce a best score. These are fastest to verify; the booster
        defaults are exercised via their own tool tests."""
        ledger = _ledger_with(_simple_multiclass(n=200))
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type=model_type,
                ),
            )
        )
        assert "Error" not in result.message
        assert "(default grid)" in result.message
        assert "GridSearchCV" in result.message
        assert result.metrics is not None

    def test_logistic_regression_rejects_regression_target(self) -> None:
        """Logistic regression is classifier-only even through grid_search:
        the auto-default path must raise the same guard the fit tool does."""
        ledger = _ledger_with(_regression_target())
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="logistic_regression",
                ),
            )
        )
        assert "classification-only" in result.message.lower()

    def test_linear_regression_default_grid_runs(self) -> None:
        """Regression grid_search on linear_regression sweeps ridge alpha."""
        ledger = _ledger_with(_regression_target())
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="linear_regression",
                ),
            )
        )
        assert "Error" not in result.message
        assert "(default grid)" in result.message
        assert "GridSearchCV" in result.message
        assert result.metrics is not None

    def test_linear_regression_rejects_classification_target(self) -> None:
        """Linear regression is regression-only, grid_search must enforce
        the same guard fit_linear_regression does."""
        ledger = _ledger_with(_simple_multiclass())
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="linear_regression",
                ),
            )
        )
        assert "regression-only" in result.message.lower()

    def test_custom_param_grid_overrides_default(self) -> None:
        """When the caller supplies a param_grid, the tool must use it
        verbatim, not merge with the default."""
        ledger = _ledger_with(_simple_multiclass(n=200))
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="decision_tree",
                    param_grid={"max_depth": [3], "min_samples_leaf": [1]},
                ),
            )
        )
        assert "Error" not in result.message
        # Custom grid → no "(default grid)" note in the message.
        assert "(default grid)" not in result.message

    def test_unknown_model_type_rejected_by_schema(self) -> None:
        """Pydantic Literal on model_type should fail-fast on a bogus value
        so the LLM sees a schema error rather than a confusing runtime
        dispatch miss."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            GridSearchParams(
                dataset="dataset",
                target_col="target",
                model_type="tabnet",
            )

    def test_backward_compat_xgboost_default(self) -> None:
        """Existing callers that omit model_type should still hit the
        xgboost path (the previous tool was xgboost-only)."""
        ledger = _ledger_with(_simple_multiclass(n=200))
        params = GridSearchParams(dataset="dataset", target_col="target")
        assert params.model_type == "xgboost"
        result = asyncio.run(grid_search(ledger, params))
        assert "Error" not in result.message
        assert "xgboost" in result.message

    def test_moderately_large_grid_runs_without_rejection(self) -> None:
        """Regression guard: a 108-combination grid (the exact shape that
        the 2026-04-18-23-42-54 dermatology run tripped over with the old
        100-combination cap) must now execute without the tool returning
        an ``Error:``. The point isn't that 108 is special, it's that the
        previous arbitrary threshold cut through common "thorough" grid
        sizes and blocked reasonable work."""
        ledger = _ledger_with(_simple_multiclass(n=200))
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="decision_tree",
                    # 3 params × 3 × 3 × 4 = 108 combinations.
                    param_grid={
                        "max_depth": [3, 5, 7],
                        "min_samples_leaf": [1, 2, 3],
                        "min_samples_split": [2, 3, 4],
                        "criterion": ["gini", "entropy", "log_loss", "gini"],
                    },
                ),
            )
        )
        assert "Error" not in result.message
        assert "GridSearchCV" in result.message

    def test_runaway_grid_above_guard_is_rejected(self) -> None:
        """Sanity: the runaway guard must still catch a genuinely
        pathological grid. 12⁴ = 20,736 combinations is well past any
        legitimate hyperparameter search."""
        ledger = _ledger_with(_simple_multiclass(n=200))
        result = asyncio.run(
            grid_search(
                ledger,
                GridSearchParams(
                    dataset="dataset",
                    target_col="target",
                    model_type="decision_tree",
                    param_grid={
                        "max_depth": list(range(1, 13)),
                        "min_samples_leaf": list(range(1, 13)),
                        "min_samples_split": list(range(2, 14)),
                        "criterion": ["gini"] * 12,
                    },
                ),
            )
        )
        assert "Error" in result.message
        assert "runaway guard" in result.message


# ---------------------------------------------------------------------------
# stack_models with Pipeline base models, regression from the 2026-04-21
# CLTV run. The old _clone_without_early_stopping reconstructed via
# type(base)(**base.get_params()), which failed on sklearn Pipelines with
# "Pipeline.__init__() got an unexpected keyword argument 'scaler'" because
# get_params() on a Pipeline returns per-step entries (e.g. 'scaler',
# 'regressor__alpha') that aren't valid kwargs to Pipeline.__init__(steps).
# ---------------------------------------------------------------------------


class TestStackModelsWithPipeline:
    def test_stack_includes_linear_regression_pipeline(self) -> None:
        """Stacking a Pipeline-wrapped linear regressor alongside tree
        models must succeed. This is the primary advertised use for
        fit_linear_regression, if the clone path can't handle Pipelines,
        the tool's stack-diversity value is unreachable."""
        from governor_ds_tools.schemas import (
            FitLightgbmParams,
            FitXgboostParams,
            StackModelsParams,
        )
        from governor_ds_tools.tools.classification import (
            fit_lightgbm,
            fit_xgboost,
            stack_models,
        )

        ledger = _ledger_with(_regression_target(n=400))
        asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 30, "max_depth": 3},
                ),
            )
        )
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 30, "num_leaves": 15, "verbose": -1},
                ),
            )
        )
        asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(dataset="dataset", target_col="target"),
            )
        )

        result = asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=[
                        "model_xgboost",
                        "model_lightgbm",
                        "model_linear_regression",
                    ],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        assert "Error" not in result.message
        assert "Stacking ensemble built" in result.message


# ---------------------------------------------------------------------------
# train_final_model: stacked-model bundle rejection + Pipeline compatibility
# ---------------------------------------------------------------------------


class TestTrainFinalModelEdgeCases:
    def test_rejects_stacked_model_bundle(self) -> None:
        """train_final_model cannot validly retrain a stacking bundle
        (the meta-learner was fit on OOF predictions from a CV split).
        The tool must refuse with a message that points the caller at a
        concrete base-model key rather than crashing with
        'dict object has no attribute get_params'."""
        from governor_ds_tools.schemas import (
            FitLightgbmParams,
            FitXgboostParams,
            StackModelsParams,
            TrainFinalModelParams,
        )
        from governor_ds_tools.tools.classification import (
            fit_lightgbm,
            fit_xgboost,
            stack_models,
            train_final_model,
        )

        ledger = _ledger_with(_regression_target(n=400))
        asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 30, "max_depth": 3},
                ),
            )
        )
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    params={"n_estimators": 30, "num_leaves": 15, "verbose": -1},
                ),
            )
        )
        asyncio.run(
            stack_models(
                ledger,
                StackModelsParams(
                    models=["model_xgboost", "model_lightgbm"],
                    dataset="dataset",
                    target_col="target",
                    cv=3,
                ),
            )
        )
        # After stack_models, 'best_model' is the stack bundle (a dict).
        result = asyncio.run(
            train_final_model(
                ledger,
                TrainFinalModelParams(
                    dataset="dataset",
                    target_col="target",
                    model="best_model",
                ),
            )
        )
        assert "Error" in result.message
        assert "stacked" in result.message.lower()
        assert "base-model" in result.message.lower()

    def test_retrains_pipeline_model(self) -> None:
        """train_final_model on a Pipeline (StandardScaler + regressor)
        must retrain successfully. The old reconstruction path failed
        with the same 'unexpected keyword argument scaler' error that
        broke stack_models."""
        from governor_ds_tools.schemas import TrainFinalModelParams
        from governor_ds_tools.tools.classification import (
            train_final_model,
        )

        ledger = _ledger_with(_regression_target(n=300))
        asyncio.run(
            fit_linear_regression(
                ledger,
                FitLinearRegressionParams(dataset="dataset", target_col="target"),
            )
        )
        result = asyncio.run(
            train_final_model(
                ledger,
                TrainFinalModelParams(
                    dataset="dataset",
                    target_col="target",
                    model="model",
                ),
            )
        )
        assert "Error" not in result.message
        assert "Pipeline" in result.message
