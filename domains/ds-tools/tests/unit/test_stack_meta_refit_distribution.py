"""Regression tests for the 2026-05-22/23 F1 pit-stop OOF→holdout gap.

The earlier stack_models flow stored the originally-passed-in bases
(trained on the full x_train) inside the bundle, but tuned the meta
on OOF predictions from CV-fold clones trained on a 200K subsample.
At holdout time the bases produced a slightly stronger prediction
distribution than the meta had seen → 3-4pp gap on both runs.

The fix: refit the bases on the (subsampled) stacking training set
after the OOF loop and store *those* in the bundle, so the bases at
inference share a distribution with the OOF clones the meta was
tuned against. The cap is also raised from 200K → 1M so mid-six-
figure Kaggle datasets aren't catastrophically weakened.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from governor_ds_tools.schemas import StackModelsParams
from governor_ds_tools.tools.classification import stack_models
from governor_mcp_kit.ledger import StateLedger


def _binary_dataset(n: int = 800, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_pos = int(n * 0.3)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.6
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


def _run_stack() -> tuple[StateLedger, dict[str, Any], list[Any]]:
    df = _binary_dataset()
    feats = ["x0", "x1", "x2"]
    m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )

    ledger = StateLedger()

    async def _go() -> tuple[dict[str, Any], list[Any]]:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m1)
        await ledger.put("model_lightgbm", m2)
        await ledger.put("_config_target_metric", "roc_auc")
        await stack_models(
            ledger,
            StackModelsParams(
                models=["model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
        bundle = await ledger.get("stacked_model")
        aux = await ledger.get("stacking_base_models")
        return bundle, aux

    bundle, aux = asyncio.run(_go())
    return ledger, bundle, [m1, m2, aux]


def test_bundle_bases_are_refits_not_passed_in_objects() -> None:
    """The bundle's base_models must be the refits performed AFTER the
    CV loop, not the original passed-in estimators. Otherwise inference
    uses bases trained on a different (full-x_train) distribution than
    the OOF meta-training distribution."""
    _ledger, bundle, originals_and_aux = _run_stack()
    m1, m2, _aux = originals_and_aux
    refit_bases = bundle["base_models"]
    assert len(refit_bases) == 2
    # Refits are fresh estimator instances, identity must differ from
    # the originally passed-in bases.
    assert refit_bases[0] is not m1
    assert refit_bases[1] is not m2


def test_stacking_base_models_key_matches_bundle() -> None:
    """The auxiliary ``stacking_base_models`` ledger key should hold the
    same refit estimators as the bundle so any downstream consumer sees
    a consistent view."""
    _ledger, bundle, originals_and_aux = _run_stack()
    aux = originals_and_aux[2]
    bundle_bases = bundle["base_models"]
    assert len(aux) == len(bundle_bases)
    for a, b in zip(aux, bundle_bases, strict=True):
        assert a is b


def test_refit_bases_match_their_class_after_clone() -> None:
    """``sklearn.base.clone`` preserves estimator class. A regression
    here would mean the refit pass silently degraded a GBM to a base
    sklearn estimator."""
    _ledger, bundle, _ = _run_stack()
    refit_bases = bundle["base_models"]
    assert type(refit_bases[0]).__name__ == "XGBClassifier"
    assert type(refit_bases[1]).__name__ == "LGBMClassifier"


def test_default_cap_is_million_rows() -> None:
    """The cap exists so a future contributor doesn't drop the safety
    valve entirely, but its value must be high enough that mid-six-
    figure-row Kaggle datasets aren't subsampled.

    Inspects the source rather than triggering a real million-row run
    (which would dominate CI time)."""
    import inspect

    from governor_ds_tools.tools import classification

    src = inspect.getsource(classification.stack_models)
    assert "max_stack_rows = 1_000_000" in src, (
        "The stack-row cap should be at least 1M so 562K-row datasets "
        "like the F1 pit-stop set aren't subsampled mid-flow. "
        f"Found: {[line for line in src.splitlines() if 'max_stack_rows' in line]}"
    )


def test_oof_and_holdout_roc_auc_within_a_sane_window() -> None:
    """The fix's whole point: OOF and holdout roc_auc should land
    within ~10pp of each other on a small synthetic stack. The 5/22
    and 5/23 F1 runs were 30-40pp apart on raw OOF vs holdout (and
    3-4pp on the meta's scored values), the bigger sanity threshold
    here accommodates the 800-row dataset's CV-fold variance while
    still catching a future regression that drops the refit pass
    entirely.
    """
    df = _binary_dataset()
    feats = ["x0", "x1", "x2"]
    m1 = XGBClassifier(n_estimators=20, max_depth=3, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m2 = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    ledger = StateLedger()

    async def _go() -> str:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:200].copy())
        await ledger.put("model_xgboost", m1)
        await ledger.put("model_lightgbm", m2)
        await ledger.put("_config_target_metric", "roc_auc")
        result = await stack_models(
            ledger,
            StackModelsParams(
                models=["model_xgboost", "model_lightgbm"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
        return result.message

    msg = asyncio.run(_go())
    # The message format is "Test roc_auc: X.XXXX (OOF mean: Y.YYYY)".
    import re

    test_match = re.search(r"Test roc_auc: (\d+\.\d+)", msg)
    oof_match = re.search(r"OOF mean: (\d+\.\d+)", msg)
    assert test_match is not None, f"no Test roc_auc in: {msg}"
    assert oof_match is not None, f"no OOF mean in: {msg}"
    test_auc = float(test_match.group(1))
    oof_auc = float(oof_match.group(1))
    # Generous window, 10pp catches a regression that re-introduces
    # the original-bases inference path while tolerating small-N noise.
    gap = abs(oof_auc - test_auc)
    assert gap < 0.10, (
        f"OOF roc_auc ({oof_auc:.4f}) and holdout roc_auc ({test_auc:.4f}) "
        f"differ by {gap:.4f}, the distribution-alignment refit pass "
        f"may have regressed."
    )


def test_regression_branch_also_refits_bases() -> None:
    """The refit pass must apply to the regression/Ridge meta branch too,
    not just classification. The two branches share the post-CV bundle
    construction code, but a future refactor could split them."""
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor

    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 3))
    y = x[:, 0] * 2 + x[:, 1] - 0.5 * x[:, 2] + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})
    feats = ["x0", "x1", "x2"]
    m1 = LinearRegression().fit(df[feats], df["target"])
    m2 = DecisionTreeRegressor(max_depth=4, random_state=42).fit(
        df[feats],
        df["target"],
    )

    ledger = StateLedger()

    async def _go() -> dict[str, Any]:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:100].copy())
        await ledger.put("model_linear", m1)
        await ledger.put("model_tree", m2)
        await ledger.put("_config_target_metric", "rmse")
        await stack_models(
            ledger,
            StackModelsParams(
                models=["model_linear", "model_tree"],
                dataset="dataset",
                target_col="target",
                cv=3,
            ),
        )
        return await ledger.get("stacked_model")

    bundle = asyncio.run(_go())
    refit_bases = bundle["base_models"]
    assert len(refit_bases) == 2
    # Refits are fresh instances, identity differs from originals.
    assert refit_bases[0] is not m1
    assert refit_bases[1] is not m2
    # Regression bundle has no n_classes and meta is Ridge.
    assert bundle["n_classes"] is None
    assert type(bundle["meta"]).__name__ == "Ridge"
