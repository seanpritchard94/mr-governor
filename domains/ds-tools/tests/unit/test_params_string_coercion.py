"""Regression test: fit_* tools accept a JSON-string of a dict for the
``params`` hyperparameter field.

The 2026-04-18-22-58-23 dermatology run had 2 calls where the LLM
serialized the ``params`` dict as a JSON string rather than a real
object (a recurring glitch with Anthropic tool-use serialization for
nested dicts):

    {"dataset": "dermatology_database_1", "target_col": "class",
     "params": "{\\"n_estimators\\": 2000, \\"max_features\\": 0.5, ...}"}

Pydantic rejected this with ``Input should be a valid dictionary``
even though the string cleanly decoded. The LLM self-corrected on
retry, but each occurrence cost a tool call, re-prompt, and a retry.
The fix: ``OptionalParams`` applies a BeforeValidator that json.loads
strings before dict-type validation runs. A real dict passes through
untouched; garbage strings still fail loudly.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from governor_ds_tools.schemas import (
    FitCatboostParams,
    FitDecisionTreeParams,
    FitLightgbmParams,
    FitLogisticRegressionParams,
    FitRandomForestParams,
    FitXgboostParams,
    GridSearchParams,
    OptunaSearchParams,
)
from governor_mcp_kit.schemas import coerce_json_object as _coerce_json_string_to_dict


class TestCoerceHelper:
    def test_passes_through_dict(self) -> None:
        d = {"n_estimators": 100}
        assert _coerce_json_string_to_dict(d) is d

    def test_passes_through_none(self) -> None:
        assert _coerce_json_string_to_dict(None) is None

    def test_parses_json_string_to_dict(self) -> None:
        s = '{"n_estimators": 2000, "max_features": 0.5}'
        result = _coerce_json_string_to_dict(s)
        assert result == {"n_estimators": 2000, "max_features": 0.5}

    def test_invalid_json_string_returns_unchanged(self) -> None:
        """If the string isn't valid JSON, pass through unchanged so the
        downstream dict-type validator raises with its standard error.
        We don't want to invent new error messages for malformed input."""
        bad = "{not real json}"
        assert _coerce_json_string_to_dict(bad) == bad


class TestFitParamsAcceptStringifiedDict:
    """Every fit_* Params model with a ``params`` field must accept the
    string-of-JSON form. Parametrized across all six classification fit
    tools — regression for any future model that might drop the
    OptionalParams annotation by accident."""

    @pytest.mark.parametrize(
        "params_cls",
        [
            FitXgboostParams,
            FitLightgbmParams,
            FitCatboostParams,
            FitRandomForestParams,
            FitDecisionTreeParams,
            FitLogisticRegressionParams,
        ],
    )
    def test_accepts_string_dict(self, params_cls: type) -> None:
        raw = {
            "dataset": "dataset",
            "target_col": "class",
            "params": '{"n_estimators": 500, "max_depth": 6}',
        }
        validated = params_cls.model_validate(raw)
        assert validated.params == {"n_estimators": 500, "max_depth": 6}

    @pytest.mark.parametrize(
        "params_cls",
        [
            FitXgboostParams,
            FitLightgbmParams,
            FitCatboostParams,
            FitRandomForestParams,
            FitDecisionTreeParams,
            FitLogisticRegressionParams,
        ],
    )
    def test_accepts_real_dict(self, params_cls: type) -> None:
        """Regression: the coercion must not break the normal path where
        the LLM sends a real dict."""
        raw = {
            "dataset": "dataset",
            "target_col": "class",
            "params": {"n_estimators": 500, "max_depth": 6},
        }
        validated = params_cls.model_validate(raw)
        assert validated.params == {"n_estimators": 500, "max_depth": 6}

    @pytest.mark.parametrize(
        "params_cls",
        [
            FitXgboostParams,
            FitLightgbmParams,
            FitCatboostParams,
            FitRandomForestParams,
            FitDecisionTreeParams,
            FitLogisticRegressionParams,
        ],
    )
    def test_accepts_none(self, params_cls: type) -> None:
        """Default (None) still works."""
        raw = {"dataset": "dataset", "target_col": "class"}
        validated = params_cls.model_validate(raw)
        assert validated.params is None

    def test_non_json_garbage_still_rejected(self) -> None:
        """A random non-JSON string must still fail with a validation
        error rather than silently coerce to something unexpected."""
        raw = {
            "dataset": "dataset",
            "target_col": "class",
            "params": "not a dict at all",
        }
        with pytest.raises(ValidationError):
            FitXgboostParams.model_validate(raw)


class TestGridSearchAcceptsStringifiedGrid:
    def test_grid_search_accepts_string_param_grid(self) -> None:
        raw = {
            "dataset": "dataset",
            "target_col": "target",
            "model_type": "random_forest",
            "param_grid": '{"n_estimators": [100, 200], "max_depth": [5, 10]}',
        }
        validated = GridSearchParams.model_validate(raw)
        assert validated.param_grid == {"n_estimators": [100, 200], "max_depth": [5, 10]}

    def test_grid_search_accepts_real_dict_grid(self) -> None:
        raw = {
            "dataset": "dataset",
            "target_col": "target",
            "model_type": "random_forest",
            "param_grid": {"n_estimators": [100, 200], "max_depth": [5, 10]},
        }
        validated = GridSearchParams.model_validate(raw)
        assert validated.param_grid == {"n_estimators": [100, 200], "max_depth": [5, 10]}


class TestOptunaAcceptsStringifiedOverrides:
    def test_optuna_accepts_string_param_overrides(self) -> None:
        raw = {
            "dataset": "dataset",
            "target_col": "target",
            "model_type": "xgboost",
            "n_trials": 20,
            "param_overrides": '{"scale_pos_weight": 2.0}',
        }
        validated = OptunaSearchParams.model_validate(raw)
        assert validated.param_overrides == {"scale_pos_weight": 2.0}
