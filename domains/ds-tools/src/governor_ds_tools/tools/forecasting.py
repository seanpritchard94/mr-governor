"""Time-series forecasting tool implementations."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import (
    CalcForecastMetricsParams,
    CrossValTsParams,
    FitArimaParams,
    FitProphetParams,
    FitXgboostTsParams,
)

if TYPE_CHECKING:
    from governor_ds_tools.ledger import Ledger

logger = logging.getLogger(__name__)


def _noop_progress(_msg: str) -> None:
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _temporal_split(
    df: pd.DataFrame, time_col: str, test_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dataframe temporally (last *test_frac* of rows as test)."""
    df = df.sort_values(time_col).reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_frac))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def _add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Add lag and rolling-window features, returning the modified df."""
    if lags is None:
        lags = [1, 7, 14]
    if rolling_windows is None:
        rolling_windows = [7, 14]

    for lag in lags:
        col_name = f"{target_col}_lag_{lag}"
        df[col_name] = df[target_col].shift(lag)

    for w in rolling_windows:
        col_name = f"{target_col}_roll_mean_{w}"
        df[col_name] = df[target_col].shift(1).rolling(w).mean()

    # Drop rows with NaN from lagging
    df = df.dropna().reset_index(drop=True)
    return df


def _mape(y_true: Any, y_pred: Any) -> float:
    """Mean Absolute Percentage Error, handling zero actuals."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if not mask.any():
        return float("inf")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def _smape(y_true: Any, y_pred: Any) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def _rmsle(y_true: Any, y_pred: Any) -> float:
    """Root Mean Squared Logarithmic Error.

    Clips predictions to zero before taking log to avoid NaN.
    """
    y_true = np.asarray(y_true)
    y_pred_clipped = np.maximum(np.asarray(y_pred), 0)
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred_clipped)) ** 2)))


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


async def fit_prophet(
    ledger: Ledger,
    params: FitProphetParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train a Prophet model on time-series data."""
    from prophet import Prophet

    progress = progress_cb or _noop_progress

    df: pd.DataFrame = await ledger.get(params.dataset)
    df = df.sort_values(params.time_col).reset_index(drop=True)

    # Prophet expects columns named 'ds' and 'y'
    prophet_df = df[[params.time_col, params.target_col]].rename(
        columns={params.time_col: "ds", params.target_col: "y"}
    )
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    train_df, test_df = _temporal_split(prophet_df, "ds")

    model_params: dict[str, Any] = params.params or {}
    progress(
        f"fitting Prophet on {len(train_df):,} training rows "
        f"({len(test_df):,} test rows), params={model_params}"
    )
    model = Prophet(**model_params)
    model.fit(train_df)
    progress("Prophet fit complete, generating predictions")

    # Predict on test period
    future = model.make_future_dataframe(periods=len(test_df), freq="D")
    forecast = model.predict(future)
    y_pred = forecast["yhat"].iloc[-len(test_df) :].values
    y_true = test_df["y"].values

    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape_val = _mape(y_true, y_pred)
    progress(f"Prophet evaluation complete, MAE: {mae:.4f}, MAPE: {mape_val:.2f}%")

    await ledger.put("model", model)
    await ledger.put("model_prophet", model)

    # Store train/test for evaluation
    full_train = df.iloc[: len(train_df)].copy()
    full_test = df.iloc[len(train_df) :].copy()
    await ledger.put("train_data", full_train)
    await ledger.put("test_data", full_test)

    return ToolResult(
        message=(
            f"Trained Prophet model. Test MAE: {mae:.4f}, MAPE: {mape_val:.2f}%. "
            f"Stored as 'model' and 'model_prophet'."
        ),
    )


async def fit_arima(
    ledger: Ledger,
    params: FitArimaParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train an ARIMA model (auto-ARIMA if no order specified)."""
    import pmdarima as pm

    progress = progress_cb or _noop_progress

    df: pd.DataFrame = await ledger.get(params.dataset)
    df = df.sort_values(params.time_col).reset_index(drop=True)

    train_df, test_df = _temporal_split(df, params.time_col)
    y_train = train_df[params.target_col].values
    y_test = test_df[params.target_col].values

    if params.order is not None:
        progress(f"fitting ARIMA(order={params.order}) on {len(y_train):,} training samples")
        model = pm.ARIMA(order=params.order, seasonal_order=params.seasonal_order)
        model.fit(y_train)
        order_str = f"order={params.order}"
        if params.seasonal_order:
            order_str += f", seasonal_order={params.seasonal_order}"
    else:
        progress(
            f"running auto_arima on {len(y_train):,} training samples "
            f"(seasonal={params.seasonal_order is not None}, stepwise=True)"
        )
        model = pm.auto_arima(
            y_train,
            seasonal=params.seasonal_order is not None,
            stepwise=True,
            suppress_warnings=True,
            trace=True,
        )
        order_str = f"order={model.order}"
        if model.seasonal_order and model.seasonal_order != (0, 0, 0, 0):
            order_str += f", seasonal_order={model.seasonal_order}"
    progress(f"ARIMA fit complete ({order_str}), generating predictions")

    y_pred = model.predict(n_periods=len(y_test))
    mae = float(np.mean(np.abs(y_test - y_pred)))
    mape_val = _mape(y_test, y_pred)
    progress(f"ARIMA evaluation complete, MAE: {mae:.4f}, MAPE: {mape_val:.2f}%")

    await ledger.put("model", model)
    await ledger.put("model_arima", model)
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    return ToolResult(
        message=(
            f"Trained ARIMA ({order_str}). "
            f"Test MAE: {mae:.4f}, MAPE: {mape_val:.2f}%. "
            f"Stored as 'model' and 'model_arima'."
        ),
    )


async def fit_xgboost_ts(
    ledger: Ledger,
    params: FitXgboostTsParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Train an XGBoost regressor with lag/rolling features for time series."""
    from xgboost import XGBRegressor  # type: ignore[attr-defined]  # xgboost does not re-export its estimators

    progress = progress_cb or _noop_progress

    df: pd.DataFrame = await ledger.get(params.dataset)
    df = df.sort_values(params.time_col).reset_index(drop=True)

    lags = params.lags or [1, 7, 14]
    rolling_windows = params.rolling_windows or [7, 14]

    # Skip internal lag creation if the FeatureEngineering phase already
    # added lag features (e.g. per-group lags via add_lag_features).
    existing_lags = [c for c in df.columns if c.startswith(f"{params.target_col}_lag_")]
    if existing_lags:
        progress(
            f"found {len(existing_lags)} existing lag features, skipping internal lag creation"
        )
    else:
        progress(
            f"adding {len(lags)} lags + {len(rolling_windows)} rolling windows on {len(df):,} rows"
        )
        df = _add_lag_features(df, params.target_col, lags, rolling_windows)

    # Temporal split (after lag feature creation)
    train_df, test_df = _temporal_split(df, params.time_col)

    from governor_ds_tools.tools._helpers import prepare_tree_features

    exclude = {params.target_col, params.time_col}
    feature_cols, dropped, has_cat = prepare_tree_features(
        train_df,
        exclude,
        caller="fit_xgboost_ts",
    )
    if dropped:
        progress(f"dropped {len(dropped)} non-numeric columns: {dropped}")

    x_train = train_df[feature_cols]
    y_train = train_df[params.target_col]
    x_test = test_df[feature_cols]
    y_test = test_df[params.target_col].values

    model_params: dict[str, Any] = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        **({"enable_categorical": True, "tree_method": "hist"} if has_cat else {}),
        **(params.params or {}),
    }
    progress(
        f"fitting XGBoost-TS on {len(x_train):,} rows x {len(feature_cols)} features, "
        f"n_estimators={model_params['n_estimators']}, max_depth={model_params['max_depth']}"
    )
    model = XGBRegressor(**model_params)
    model.fit(x_train, y_train)
    progress("XGBoost-TS fit complete, evaluating on test set")

    y_pred = model.predict(x_test)
    mae = float(np.mean(np.abs(y_test - y_pred)))
    mape_val = _mape(y_test, y_pred)
    progress(f"XGBoost-TS evaluation complete, MAE: {mae:.4f}, MAPE: {mape_val:.2f}%")

    await ledger.put("model", model)
    await ledger.put("model_xgboost_ts", model)
    await ledger.put("train_data", train_df)
    await ledger.put("test_data", test_df)

    return ToolResult(
        message=(
            f"Trained XGBoost-TS with {len(lags)} lags + {len(rolling_windows)} rolling windows. "
            f"Test MAE: {mae:.4f}, MAPE: {mape_val:.2f}%. "
            f"Stored as 'model' and 'model_xgboost_ts'."
        ),
    )


async def cross_val_ts(
    ledger: Ledger,
    params: CrossValTsParams,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> ToolResult:
    """Time-series cross-validation with expanding window."""
    from sklearn.metrics import mean_absolute_error

    from governor_ds_tools.tools._helpers import _ROW_UID_COLUMN

    progress = progress_cb or _noop_progress

    df: pd.DataFrame = await ledger.get(params.dataset)
    df = df.sort_values(params.time_col).reset_index(drop=True)

    n = len(df)
    fold_size = n // (params.n_splits + 1)
    scores = []

    model_template = await ledger.get(params.model)

    # If the target was log1p-transformed, report MAE in raw target units
    # so CV is directly comparable to calc_forecast_metrics output and to
    # competition baselines. The flag can be stale after a backtrack, so
    # verify via magnitude: log1p values are always < 25 in practice.
    try:
        log_cols: list[str] = await ledger.get("_config_log_transformed_cols")
    except KeyError, TypeError:
        log_cols = []
    target_is_logged = (
        params.target_col in log_cols and float(np.max(np.abs(df[params.target_col].values))) < 25
    )

    progress(
        f"starting {params.n_splits}-fold expanding-window CV on {n:,} rows "
        f"(fold_size={fold_size:,}, model={type(model_template).__name__})"
    )

    for i in range(params.n_splits):
        train_end = fold_size * (i + 1)
        test_end = min(train_end + fold_size, n)
        if test_end <= train_end:
            break

        train_fold = df.iloc[:train_end]
        test_fold = df.iloc[train_end:test_end]

        feature_cols = [
            c for c in df.columns if c not in (params.target_col, params.time_col, _ROW_UID_COLUMN)
        ]
        x_train = train_fold[feature_cols]
        y_train = train_fold[params.target_col]
        x_test = test_fold[feature_cols]
        y_test = test_fold[params.target_col].values

        progress(
            f"CV fold {i + 1}/{params.n_splits}: training on {len(train_fold):,}, testing on {len(test_fold):,}"
        )
        # Clone and fit
        fold_model = type(model_template)(**model_template.get_params())
        fold_model.fit(x_train, y_train)
        y_pred = fold_model.predict(x_test)

        if target_is_logged:
            y_test_eval = np.expm1(y_test)
            y_pred_eval = np.expm1(y_pred)
        else:
            y_test_eval = y_test
            y_pred_eval = y_pred
        fold_mae = mean_absolute_error(y_test_eval, y_pred_eval)
        scores.append(fold_mae)
        progress(f"CV fold {i + 1}/{params.n_splits} complete, MAE: {fold_mae:.4f}")

    mean_mae = float(np.mean(scores))
    std_mae = float(np.std(scores))

    await ledger.put("cv_ts_scores", scores)

    return ToolResult(
        message=(
            f"Time-series CV ({params.n_splits} folds, expanding window). "
            f"MAE: {mean_mae:.4f} +/- {std_mae:.4f}. "
            f"Per-fold: {[f'{s:.4f}' for s in scores]}."
        ),
    )


async def calc_forecast_metrics(ledger: Ledger, params: CalcForecastMetricsParams) -> ToolResult:
    """Compute forecasting metrics: MAE, RMSE, RMSLE, MAPE, SMAPE."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    from governor_ds_tools.tools._helpers import (
        _ROW_UID_COLUMN,
        _get_target_metric,
    )

    model = await ledger.get(params.model)
    test_df: pd.DataFrame = await ledger.get(params.test_data)
    configured_metric = await _get_target_metric(ledger)

    # Determine prediction strategy based on model type
    exclude_cols = {params.target_col, _ROW_UID_COLUMN}
    if params.time_col:
        exclude_cols.add(params.time_col)

    if hasattr(model, "make_future_dataframe"):
        # Prophet, expects a dataframe with 'ds' column
        time_col = params.time_col or next(
            (c for c in test_df.columns if "date" in c.lower() or "time" in c.lower()), None
        )
        prophet_df = (
            pd.DataFrame({"ds": pd.to_datetime(test_df[time_col])}) if time_col else test_df
        )
        forecast = model.predict(prophet_df)
        y_pred = forecast["yhat"].values
    elif hasattr(model, "predict") and not hasattr(model, "arima_res_"):
        # Sklearn / XGBoost-style, use the model's own feature names if available
        # to avoid mismatch when test_data has been mutated by backtrack iterations.
        model_features = None
        if hasattr(model, "get_booster"):
            # XGBoost: get feature names from the booster
            model_features = model.get_booster().feature_names
        elif hasattr(model, "feature_names_in_"):
            # sklearn estimators
            model_features = list(model.feature_names_in_)

        if model_features:
            # Use exactly the features the model was trained on
            missing = [f for f in model_features if f not in test_df.columns]
            if missing:
                return ToolResult(
                    message=(
                        f"Error: model expects features not in test data: {missing[:10]}"
                        f"{'...' if len(missing) > 10 else ''}. "
                        f"Test data has {len(test_df.columns)} columns, model expects {len(model_features)}."
                    )
                )
            feature_cols = model_features
        else:
            # Fallback: select numeric columns excluding target/time
            feature_cols = [
                c
                for c in test_df.columns
                if c not in exclude_cols and test_df[c].dtype.kind in ("i", "f", "u")
            ]
        y_pred = model.predict(test_df[feature_cols])
    else:
        # ARIMA-style (pmdarima), predict next N periods
        y_pred = model.predict(n_periods=len(test_df))

    y_true = test_df[params.target_col].values

    # Check if the target was log-transformed. When it was, predictions
    # and truth are both in log1p-space; every reported metric needs to
    # be back in raw target units so downstream readers aren't comparing
    # log-space numbers against competition baselines in raw units.
    # The flag can be stale after a backtrack (first pass logged, second
    # pass didn't), so verify: log1p values are always < 25 in practice.
    try:
        log_cols: list[str] = await ledger.get("_config_log_transformed_cols")
    except KeyError, TypeError:
        log_cols = []
    target_is_logged = params.target_col in log_cols and float(np.max(np.abs(y_true))) < 25

    if target_is_logged:
        # RMSLE of the raw target equals RMSE of the log1p-space values
        # (the log1p transform already supplies the log inside RMSLE:
        # applying it again would double-log).
        rmsle_val = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        # Every other metric is reported in raw target units.
        y_true_raw = np.expm1(y_true)
        y_pred_raw = np.expm1(y_pred)
        mae = mean_absolute_error(y_true_raw, y_pred_raw)
        rmse = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
        mape_val = _mape(y_true_raw, y_pred_raw)
        smape_val = _smape(y_true_raw, y_pred_raw)
    else:
        mae = mean_absolute_error(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        rmsle_val = _rmsle(y_true, y_pred)
        mape_val = _mape(y_true, y_pred)
        smape_val = _smape(y_true, y_pred)

    metrics = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "rmsle": round(rmsle_val, 4),
        "mape": round(mape_val, 2),
        "smape": round(smape_val, 2),
    }
    await ledger.put("metrics", metrics)
    # Mirror calc_metrics: flip the "computed at least once" flag when
    # the configured target metric actually evaluated. summary.json
    # reads this back out to surface configured-vs-effective mismatches.
    if (
        configured_metric
        and configured_metric in metrics
        and isinstance(
            metrics[configured_metric],
            (int, float),
        )
    ):
        await ledger.put("_target_metric_ever_computed", True)

    # Build message with target metric highlighted
    lines = ["Forecast metrics:"]
    for k, v in metrics.items():
        unit = "%" if k in ("mape", "smape") else ""
        marker = " ← TARGET" if configured_metric and k == configured_metric else ""
        lines.append(f"  {k}: {v}{unit}{marker}")
    if configured_metric:
        target_val = metrics.get(configured_metric, "N/A")
        lines.append(f"\nTarget metric ({configured_metric}): {target_val}")

    return ToolResult(
        message="\n".join(lines),
    )
