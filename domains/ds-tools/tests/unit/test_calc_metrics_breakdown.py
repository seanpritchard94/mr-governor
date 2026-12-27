"""Tests for the ``breakdown_by`` parameter on ``calc_metrics``.

Motivated by the s6e5 2023 regime year, where pit rate is ~1% vs ~28%
elsewhere, the model learns Year as a regime indicator, overall AUC
looks fine while the rare-event slice collapses, and the existing
single-row metric output gives no warning. ``breakdown_by`` adds a
per-segment table and flags slices whose positive-class rate diverges
from overall by >5×.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from governor_ds_tools.results import ToolResult
from governor_ds_tools.schemas import CalcMetricsParams
from governor_ds_tools.tools.evaluation import (
    _compute_segment_breakdown,
    calc_metrics,
)
from governor_mcp_kit.ledger import StateLedger


def _ledger_with_model_and_test(
    test: pd.DataFrame,
    train: pd.DataFrame,
    target: str = "y",
    metric: str = "roc_auc",
) -> tuple[StateLedger, LogisticRegression]:
    """Fit a tiny LR + populate the ledger to mimic post-fit state.

    Fits on every non-target column so calc_metrics's schema check
    accepts the test_data shape (it rejects feature drift between
    fit-time and score-time). breakdown_by works on any column that's
    in test_data, feature, segment marker, or both.
    """
    feature_cols = [c for c in train.columns if c != target]
    model = LogisticRegression(max_iter=1000).fit(train[feature_cols], train[target])

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", train)
        await ledger.put("test_data", test)
        await ledger.put("model", model)
        await ledger.put("_config_target_metric", metric)

    asyncio.run(_setup())
    return ledger, model


def _run(ledger: StateLedger, params: CalcMetricsParams) -> ToolResult:
    return asyncio.run(calc_metrics(ledger, params))


# ---------------------------------------------------------------------------
# breakdown_by absent, preserve historical behavior.
# ---------------------------------------------------------------------------


def test_breakdown_by_absent_leaves_output_unchanged() -> None:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "Year": np.where(rng.random(n) < 0.5, 2024, 2025),
            "y": rng.integers(0, 2, size=n),
        }
    )
    train, test = df.iloc[:160].copy(), df.iloc[160:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
        ),
    )
    msg = result.message or ""

    # Historical output paths still present.
    assert "Metrics:" in msg
    assert "Per-class recall:" in msg
    # No breakdown section.
    assert "breakdown" not in msg.lower()


# ---------------------------------------------------------------------------
# breakdown_by, happy path, regime-divergence flag fires.
# ---------------------------------------------------------------------------


def test_breakdown_by_flags_regime_divergence() -> None:
    # Construct a clean s6e5-shaped regime: 2024 and 2025 have ~30%
    # positive class, 2023 has ~1%. The model is just LR on x0/x1 so
    # it doesn't have a great picture; we're testing the breakdown
    # surface, not model quality.
    rng = np.random.default_rng(0)

    def _make_group(year: int, n: int, pos_rate: float) -> pd.DataFrame:
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        y = rng.random(n) < pos_rate
        return pd.DataFrame(
            {
                "x0": x0,
                "x1": x1,
                "Year": year,
                "y": y.astype(int),
            }
        )

    df = pd.concat(
        [
            _make_group(2024, 800, 0.30),
            _make_group(2025, 800, 0.30),
            _make_group(2023, 800, 0.01),  # the regime year
        ],
        ignore_index=True,
    )
    # Shuffle so train and test both span all three years, otherwise
    # contiguous slicing puts a whole year in only one side.
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train, test = df.iloc[:1800].copy(), df.iloc[1800:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="Year",
        ),
    )
    msg = result.message or ""

    # Breakdown table appears, lists all three years.
    assert "Per-Year breakdown:" in msg
    assert "2023" in msg
    assert "2024" in msg
    assert "2025" in msg

    # The 2023 slice has 1% pos rate vs overall ~21%, ratio ~20×,
    # well above the 5× threshold. Flag should fire.
    assert "regime divergence" in msg
    # The warning footer should name 2023 specifically.
    assert "Regime divergence flagged" in msg
    assert "'2023'" in msg


def test_breakdown_by_does_not_flag_normal_class_imbalance() -> None:
    # 2023 has 15% pos rate, others have 30%, that's a 2× difference,
    # well below the 5× threshold. Should NOT flag.
    rng = np.random.default_rng(0)

    def _make(year: int, n: int, p: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "x0": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "Year": year,
                "y": (rng.random(n) < p).astype(int),
            }
        )

    df = pd.concat(
        [
            _make(2024, 800, 0.30),
            _make(2025, 800, 0.30),
            _make(2023, 800, 0.15),
        ],
        ignore_index=True,
    )
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train, test = df.iloc[:1800].copy(), df.iloc[1800:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="Year",
        ),
    )
    msg = result.message or ""

    # Table present, no regime flag.
    assert "Per-Year breakdown:" in msg
    assert "regime divergence" not in msg
    assert "Regime divergence flagged" not in msg


# ---------------------------------------------------------------------------
# breakdown_by error paths.
# ---------------------------------------------------------------------------


def test_breakdown_by_missing_column_returns_helpful_error() -> None:
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "y": rng.integers(0, 2, size=n),
        }
    )
    train, test = df.iloc[:80].copy(), df.iloc[80:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="DoesNotExist",
        ),
    )
    msg = result.message or ""
    # Historical metrics still computed and reported.
    assert "Metrics:" in msg
    # Error surfaced inline.
    assert "breakdown_by error" in msg
    assert "'DoesNotExist'" in msg
    assert "not in test_data" in msg


def test_breakdown_by_target_col_refused() -> None:
    rng = np.random.default_rng(0)
    n = 100
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "y": rng.integers(0, 2, size=n),
        }
    )
    train, test = df.iloc[:80].copy(), df.iloc[80:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="y",
        ),
    )
    msg = result.message or ""
    assert "breakdown_by error" in msg
    assert "target column" in msg


def test_breakdown_by_high_cardinality_capped() -> None:
    # 100 distinct integer driver IDs exceed the 50-cap. Use numeric
    # IDs so the LR model can fit on the same frame; the cap check
    # is what the test cares about. Shuffle so the test split sees
    # all 100 IDs (contiguous slicing without shuffle would have only
    # a fraction).
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "DriverId": list(range(100)) * 6,
            "y": rng.integers(0, 2, size=n),
        }
    )
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train, test = df.iloc[:480].copy(), df.iloc[480:].copy()
    assert test["DriverId"].nunique() > 50  # confirm trigger condition
    ledger, _ = _ledger_with_model_and_test(test, train)

    result = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="DriverId",
        ),
    )
    msg = result.message or ""
    assert "breakdown_by error" in msg
    assert "capped at 50" in msg


# ---------------------------------------------------------------------------
# Direct unit test on the helper (faster than going through calc_metrics).
# ---------------------------------------------------------------------------


def test_compute_segment_breakdown_returns_structured_dict() -> None:
    df = pd.DataFrame(
        {
            "x0": np.arange(20.0),
            "Year": [2023] * 5 + [2024] * 10 + [2025] * 5,
            "y": [
                *[0, 1, 0, 0, 0],
                *[0, 0, 1, 1, 1, 0, 0, 1, 0, 1],
                *[1, 1, 0, 1, 0],
            ],
        }
    )
    y_true = df["y"]
    y_pred = df["y"].to_numpy()  # perfect predictions for the test
    breakdown, err = _compute_segment_breakdown(
        df=df,
        breakdown_by="Year",
        target_col="y",
        y_true=y_true,
        y_pred=y_pred,
        y_proba=None,
        is_classification=True,
        configured_metric="balanced_accuracy",
    )
    assert err is None
    assert breakdown is not None
    assert set(breakdown["groups"].keys()) == {"2023", "2024", "2025"}
    assert breakdown["groups"]["2023"]["count"] == 5
    assert "pos_rate" in breakdown["groups"]["2023"]
    assert breakdown["metric_name"] == "balanced_accuracy"
    assert breakdown["task_shape"] == "binary"


# ---------------------------------------------------------------------------
# Multiclass classification, class_rates table + max-class-ratio flag.
# ---------------------------------------------------------------------------


def test_multiclass_breakdown_emits_class_rates_and_flag() -> None:
    # 3-class problem. Region A and B have ~uniform 33/33/33. Region C
    # has class 2 boosted to 90%, that's a >5× rate vs overall's
    # ~37% for class 2 on the boosted slice's side. Flag should fire.
    rng = np.random.default_rng(0)

    def _make_region(label: str, n: int, probs: list[float]) -> pd.DataFrame:
        y = rng.choice([0, 1, 2], size=n, p=probs)
        return pd.DataFrame(
            {
                "x0": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "Region": label,
                "y": y,
            }
        )

    df = pd.concat(
        [
            _make_region("A", 800, [0.33, 0.33, 0.34]),
            _make_region("B", 800, [0.33, 0.33, 0.34]),
            # Note: 0.02 for class 0 vs overall ~0.23, ratio ~11×.
            _make_region("C", 800, [0.02, 0.08, 0.90]),
        ],
        ignore_index=True,
    )
    df["Region"] = df["Region"].astype("category")
    y_true = df["y"]
    y_pred = df["y"].to_numpy()  # perfect, focus is on the breakdown shape

    breakdown, err = _compute_segment_breakdown(
        df=df,
        breakdown_by="Region",
        target_col="y",
        y_true=y_true,
        y_pred=y_pred,
        y_proba=None,
        is_classification=True,
        configured_metric="balanced_accuracy",
    )
    assert err is None
    assert breakdown is not None
    assert breakdown["task_shape"] == "multiclass"
    # class_rates is reported per-group instead of pos_rate.
    region_c = breakdown["groups"]["C"]
    assert "class_rates" in region_c
    assert "pos_rate" not in region_c
    # Region C flagged; A and B not.
    assert breakdown["groups"]["C"]["regime_flag"] is True
    assert breakdown["groups"]["A"]["regime_flag"] is False
    assert breakdown["groups"]["B"]["regime_flag"] is False


def test_multiclass_breakdown_does_not_flag_uniform_distribution() -> None:
    # All three regions have similar class distributions. No flag.
    rng = np.random.default_rng(0)

    def _make_region(label: str, n: int) -> pd.DataFrame:
        y = rng.choice([0, 1, 2], size=n, p=[0.33, 0.33, 0.34])
        return pd.DataFrame(
            {
                "x0": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "Region": label,
                "y": y,
            }
        )

    df = pd.concat([_make_region(f"R{i}", 500) for i in range(3)], ignore_index=True)

    breakdown, err = _compute_segment_breakdown(
        df=df,
        breakdown_by="Region",
        target_col="y",
        y_true=df["y"],
        y_pred=df["y"].to_numpy(),
        y_proba=None,
        is_classification=True,
        configured_metric="balanced_accuracy",
    )
    assert err is None
    assert breakdown is not None
    assert breakdown["task_shape"] == "multiclass"
    assert all(not g["regime_flag"] for g in breakdown["groups"].values())


# ---------------------------------------------------------------------------
# Regression, target-mean/std + standardized-mean-shift flag.
# ---------------------------------------------------------------------------


def test_regression_breakdown_emits_target_stats_and_flag() -> None:
    # Sales-forecasting-style: Region A and B have y ~ N(10, 2),
    # Region C is a "holiday" region with y ~ N(100, 5). 90σ shift:
    # well above the 2σ threshold. Flag should fire.
    rng = np.random.default_rng(0)

    def _make(label: str, n: int, mean: float, std: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "x0": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "Region": label,
                "y": rng.normal(loc=mean, scale=std, size=n),
            }
        )

    df = pd.concat(
        [
            _make("A", 500, 10.0, 2.0),
            _make("B", 500, 10.0, 2.0),
            _make("C", 500, 100.0, 5.0),  # the regime segment
        ],
        ignore_index=True,
    )
    y_true = df["y"]
    y_pred = df["y"].to_numpy()  # perfect, focus is the breakdown shape

    breakdown, err = _compute_segment_breakdown(
        df=df,
        breakdown_by="Region",
        target_col="y",
        y_true=y_true,
        y_pred=y_pred,
        y_proba=None,
        is_classification=False,
        configured_metric="rmse",
    )
    assert err is None
    assert breakdown is not None
    assert breakdown["task_shape"] == "regression"
    region_c = breakdown["groups"]["C"]
    assert "target_mean" in region_c
    assert "target_std" in region_c
    assert region_c["target_mean"] > 80.0  # actually fitted, not just claimed
    assert region_c["regime_flag"] is True
    # A and B don't trip the flag (~0σ from overall in the heavy
    # presence of C, actually they end up shifted because C drags the
    # mean upward by ~30, careful: A's mean ~10, overall mean ~40,
    # std ~40, so A's z ~30/40 = 0.75, within 2σ).
    assert breakdown["groups"]["A"]["regime_flag"] is False


def test_regression_breakdown_does_not_flag_normal_variation() -> None:
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "Region": rng.choice(["A", "B", "C"], size=n),
            "y": rng.normal(loc=10.0, scale=3.0, size=n),
        }
    )
    breakdown, err = _compute_segment_breakdown(
        df=df,
        breakdown_by="Region",
        target_col="y",
        y_true=df["y"],
        y_pred=df["y"].to_numpy(),
        y_proba=None,
        is_classification=False,
        configured_metric="rmse",
    )
    assert err is None
    assert breakdown is not None
    assert breakdown["task_shape"] == "regression"
    assert all(not g["regime_flag"] for g in breakdown["groups"].values())


# ---------------------------------------------------------------------------
# max_breakdown_cardinality, opt-in for high-cardinality breakdowns.
# ---------------------------------------------------------------------------


def test_max_breakdown_cardinality_allows_higher_cap() -> None:
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "DriverId": list(range(100)) * 6,
            "y": rng.integers(0, 2, size=n),
        }
    )
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    train, test = df.iloc[:480].copy(), df.iloc[480:].copy()
    ledger, _ = _ledger_with_model_and_test(test, train)

    # Default cap (50) refuses…
    res_default = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="DriverId",
        ),
    )
    assert "capped at 50" in (res_default.message or "")

    # …but a raised cap accepts.
    res_raised = _run(
        ledger,
        CalcMetricsParams(
            model="model",
            target_col="y",
            breakdown_by="DriverId",
            max_breakdown_cardinality=200,
        ),
    )
    msg = res_raised.message or ""
    assert "breakdown_by error" not in msg
    assert "Per-DriverId breakdown:" in msg
