"""Pre-meta correlation guard for stack_models (docs/post_s6e5_followups.md item C).

Redundant base models (e.g. two GBDTs on the same features sit at
Spearman 0.96-0.98 on the s6e5 F1 dataset) give the meta-learner
near-collinear columns: it assigns one a negative coefficient and gains
no diversity. The guard computes pairwise Spearman of the base OOF
predictions *before* the meta-fit and:

  * refuses when any pair correlates above 0.99 (effectively the same
    predictor), naming the weaker base to drop;
  * warns between 0.97 and 0.99 without blocking.

Architecturally different bases stay below the warn threshold and stack
cleanly.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from governor_ds_tools.schemas import StackModelsParams
from governor_ds_tools.tools.classification import (
    _base_oof_correlation_guard,
    stack_models,
)
from governor_mcp_kit.ledger import StateLedger


def _binary_dataset(n: int = 800) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=n) < 0.35).astype(int)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


# ---------------------------------------------------------------------------
# Unit tests on the guard helper directly (deterministic OOF matrices)
# ---------------------------------------------------------------------------


def test_guard_refuses_near_identical_bases() -> None:
    """Two bases with ~identical OOF predictions correlate >0.99 -> refuse,
    naming the weaker base to drop."""
    rng = np.random.default_rng(1)
    n = 500
    y = (rng.uniform(size=n) < 0.4).astype(int)
    # Base A's positive-class prob tracks y with a little noise; base B is
    # A plus a tiny perturbation -> Spearman ~1.0.
    pa = np.clip(y * 0.7 + rng.normal(scale=0.05, size=n) + 0.15, 0, 1)
    pb = np.clip(pa + rng.normal(scale=1e-4, size=n), 0, 1)
    # oof_meta layout for binary: [base0_neg, base0_pos, base1_neg, base1_pos]
    oof_meta = np.column_stack([1 - pa, pa, 1 - pb, pb])

    refuse_msg, warn_note = _base_oof_correlation_guard(
        oof_meta,
        ["model_a", "model_b"],
        is_classification=True,
        n_classes=2,
        y=y,
        metric_name="roc_auc",
    )
    assert warn_note == ""
    assert refuse_msg is not None
    assert refuse_msg.startswith("Error:")
    assert "refused" in refuse_msg
    # Both bases named; the weaker (a or b) suggested for dropping.
    assert "model_a" in refuse_msg
    assert "model_b" in refuse_msg


def test_guard_warns_in_band_without_refusing() -> None:
    """A pair correlated between 0.97 and 0.99 warns but does not refuse."""
    rng = np.random.default_rng(2)
    n = 4000
    y = (rng.uniform(size=n) < 0.4).astype(int)
    # Shared component + independent noise. corr ~= var(common)/(var(common)
    # + noise_var) = 1/(1 + 0.14**2) ~= 0.98, landing in the warn band.
    common = rng.normal(size=n)

    def sig(z: np.ndarray) -> np.ndarray:  # monotonic -> preserves Spearman
        return 1.0 / (1.0 + np.exp(-z))

    pa = sig(common + rng.normal(scale=0.14, size=n))
    pb = sig(common + rng.normal(scale=0.14, size=n))
    oof_meta = np.column_stack([1 - pa, pa, 1 - pb, pb])

    from scipy.stats import spearmanr

    rho = abs(spearmanr(pa, pb).statistic)
    # Sanity: the constructed pair lands in the warn band.
    assert 0.97 < rho <= 0.99, f"setup rho={rho:.4f} outside warn band"

    refuse_msg, warn_note = _base_oof_correlation_guard(
        oof_meta,
        ["model_a", "model_b"],
        is_classification=True,
        n_classes=2,
        y=y,
        metric_name="roc_auc",
    )
    assert refuse_msg is None
    assert warn_note != ""
    assert "WARNING" in warn_note


def test_guard_silent_for_decorrelated_bases() -> None:
    """Independent OOF predictions stay below the warn threshold -> no note."""
    rng = np.random.default_rng(3)
    n = 2000
    y = (rng.uniform(size=n) < 0.4).astype(int)
    pa = np.clip(y * 0.4 + rng.normal(scale=0.3, size=n) + 0.3, 0.001, 0.999)
    pb = np.clip(y * 0.4 + rng.normal(scale=0.3, size=n) + 0.3, 0.001, 0.999)
    oof_meta = np.column_stack([1 - pa, pa, 1 - pb, pb])

    refuse_msg, warn_note = _base_oof_correlation_guard(
        oof_meta,
        ["model_a", "model_b"],
        is_classification=True,
        n_classes=2,
        y=y,
        metric_name="roc_auc",
    )
    assert refuse_msg is None
    assert warn_note == ""


def test_guard_skips_multiclass() -> None:
    """Multiclass (n_classes > 2) has no single representative vector ->
    the guard is a no-op."""
    rng = np.random.default_rng(4)
    n = 300
    y = rng.integers(0, 3, size=n)
    oof_meta = rng.uniform(size=(n, 6))  # 2 bases * 3 classes
    refuse_msg, warn_note = _base_oof_correlation_guard(
        oof_meta,
        ["model_a", "model_b"],
        is_classification=True,
        n_classes=3,
        y=y,
        metric_name="accuracy",
    )
    assert refuse_msg is None
    assert warn_note == ""


def test_guard_regression_branch_refuses() -> None:
    """Regression OOF columns correlate >0.99 -> refuse."""
    rng = np.random.default_rng(5)
    n = 500
    y = rng.normal(size=n)
    pa = y + rng.normal(scale=0.1, size=n)
    pb = pa + rng.normal(scale=1e-4, size=n)
    oof_meta = np.column_stack([pa, pb])
    refuse_msg, _warn = _base_oof_correlation_guard(
        oof_meta,
        ["model_a", "model_b"],
        is_classification=False,
        n_classes=None,
        y=y,
        metric_name="rmse",
    )
    assert refuse_msg is not None
    assert refuse_msg.startswith("Error:")


# ---------------------------------------------------------------------------
# End-to-end through stack_models: duplicate bases trip the refusal
# ---------------------------------------------------------------------------


def test_stack_models_refuses_duplicate_bases() -> None:
    """Two identically-configured LightGBMs on the same features produce
    near-identical OOF predictions; stack_models refuses before the meta-fit
    and stores no bundle."""
    df = _binary_dataset()
    feats = ["x0", "x1", "x2"]
    m1 = LGBMClassifier(n_estimators=30, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=30, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    ledger = StateLedger()

    async def _run() -> tuple[object, list[str]]:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_lgbm_a", m1)
        await ledger.put("model_lgbm_b", m2)
        await ledger.put("_config_target_metric", "roc_auc")
        result = await stack_models(
            ledger,
            StackModelsParams(
                models=["model_lgbm_a", "model_lgbm_b"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
        keys = await ledger.list_keys()
        return result, keys

    result, keys = asyncio.run(_run())
    assert result.message.startswith("Error:")
    assert "refused" in result.message
    # No bundle persisted when the guard refuses.
    assert "stacked_model" not in keys
