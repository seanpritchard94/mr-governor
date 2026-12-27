"""Regression test for blend_models's feature-name comparison.

The 2026-05-28-22:23 s6e5 run refused blend_models twice (calls 124,
127) with::

    Error: model 'best_model' was trained on a different feature set
    than the current dataset.

,  but no FE had run between the models' fit time and the blend call.
The root cause was the ad-hoc schema check in blend_models doing
byte-equal name comparison: LightGBM internally sanitises whitespace
in feature names (``LapTime (s)`` -> ``LapTime_(s)``) and stores the
sanitised form in ``feature_name_``. The dataset column still reads
``LapTime (s)``. The two strings aren't equal, the check refused:
even though LightGBM accepts either at predict time.

Fix: blend_models now delegates the schema check to
``_check_feature_schema`` (the canonical version, used by calc_metrics
and eval_report), which normalises both sides before comparing.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from governor_ds_tools.schemas import BlendModelsParams
from governor_ds_tools.tools.classification import blend_models
from governor_mcp_kit.ledger import StateLedger


def _dataset_with_whitespace_columns(n: int = 600) -> pd.DataFrame:
    """Mirror the s6e5 column naming: at least one feature has whitespace."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=n)
    return pd.DataFrame(
        {
            "LapTime (s)": rng.normal(loc=90.0, scale=5.0, size=n),
            "TyreLife": rng.normal(loc=10.0, scale=3.0, size=n),
            "RaceProgress": rng.random(n),
            "target": y,
        }
    )


def test_blend_accepts_lightgbm_with_sanitized_feature_names() -> None:
    df = _dataset_with_whitespace_columns()
    feats = ["LapTime (s)", "TyreLife", "RaceProgress"]

    # Fit two LightGBM models on the dataset. Internally LightGBM
    # sanitises 'LapTime (s)' -> 'LapTime_(s)' and stores the sanitised
    # form in feature_name_. The dataset itself still has the spaced
    # name. Before the fix, blend_models's byte-equal comparison
    # refused this configuration with a misleading "different feature
    # set" message.
    m_a = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df[feats],
        df["target"],
    )
    m_b = LGBMClassifier(n_estimators=20, verbose=-1, random_state=7).fit(
        df[feats],
        df["target"],
    )
    # Sanity: confirm the test really does exercise the
    # sanitisation difference. If LightGBM ever stops normalising
    # whitespace this assertion will fail loudly and the test
    # author will know to update the regression scenario.
    stored_names = list(m_a.booster_.feature_name())
    assert any("_(s)" in n for n in stored_names), (
        f"expected LightGBM to sanitise 'LapTime (s)'; got {stored_names}"
    )

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)
        await ledger.put("test_data", df.iloc[:100])
        await ledger.put("model_lightgbm_a", m_a)
        await ledger.put("model_lightgbm_b", m_b)

    asyncio.run(_setup())

    result = asyncio.run(
        blend_models(
            ledger,
            BlendModelsParams(
                dataset="dataset",
                models=["model_lightgbm_a", "model_lightgbm_b"],
                target_col="target",
            ),
        ),
    )
    msg = result.message or ""
    # No more false-positive schema-drift refusal.
    assert "different feature set" not in msg, msg
    assert "Error" not in msg, msg


def test_blend_still_refuses_genuine_schema_drift() -> None:
    """Regression: the fix doesn't weaken the legitimate refusal.

    Fit a model on three features, then blend against a dataset that
    has only two of them. blend_models must still refuse, the issue
    in the bug case wasn't that the check existed, it was that the
    check used byte-equal comparison on LightGBM-sanitised names.
    """
    df_train = _dataset_with_whitespace_columns()
    feats_full = ["LapTime (s)", "TyreLife", "RaceProgress"]
    m = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42).fit(
        df_train[feats_full],
        df_train["target"],
    )

    # Build a test set missing one of the training features.
    df_test = df_train.drop(columns=["RaceProgress"]).iloc[:100]

    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df_train.drop(columns=["RaceProgress"]))
        await ledger.put("test_data", df_test)
        await ledger.put("model_lightgbm", m)

    asyncio.run(_setup())

    result = asyncio.run(
        blend_models(
            ledger,
            BlendModelsParams(
                dataset="dataset",
                models=["model_lightgbm"],
                target_col="target",
            ),
        ),
    )
    msg = result.message or ""
    # Refusal still fires, the legitimate drift case is unchanged.
    assert "Error" in msg
    # The canonical helper's missing/extra columns format surfaces.
    assert "RaceProgress" in msg or "feature schema has drifted" in msg
