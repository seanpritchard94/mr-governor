"""Tests for the fit_mlp tool, sklearn MLPClassifier in a StandardScaler pipeline.

fit_mlp is the primary non-tree base for stack diversity. The contract:

1. Classifier-only (regression targets rejected with a clear error).
2. Stored as a Pipeline(StandardScaler → MLPClassifier) so downstream
   tools that call .predict() go through the scaler automatically.
3. Categorical-dtype inputs encoded to integer codes upstream (matches
   the fit_logistic_regression path).
4. Registered in the MCP _TOOL_TABLE / _TOOL_DESCRIPTIONS, and present
   in _SLOW_TOOLS (~2 min train on hundreds of thousands of rows).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import FitMLPParams
from governor_ds_tools.tools.classification import fit_mlp
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


def _binary_dataset(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)
    # Non-linear decision boundary so the MLP has signal to learn.
    target = ((x0**2 + x1**2) > 1.5).astype(int)
    return pd.DataFrame({"x0": x0, "x1": x1, "target": target})


def _regression_dataset(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "x0": rng.normal(0, 1, n),
            "x1": rng.normal(0, 1, n),
            "target": rng.normal(0, 1, n),
        }
    )


def _dataset_with_category(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = _binary_dataset(n)
    df["cat"] = pd.Categorical(rng.choice(["a", "b", "c"], n))
    return df


class TestFitMLPBasic:
    def test_stores_pipeline_with_scaler(self) -> None:
        """The stored model must be a Pipeline(StandardScaler → MLP).
        This is the leak-safety contract: downstream tools that call
        .predict() go through the scaler automatically, and each CV
        fold's scaler is fit on that fold's training data only."""
        ledger = _ledger_with(_binary_dataset())
        asyncio.run(
            fit_mlp(
                ledger,
                FitMLPParams(dataset="dataset", target_col="target"),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        model = asyncio.run(_read())
        assert isinstance(model, Pipeline)
        assert isinstance(model.named_steps["scaler"], StandardScaler)
        assert isinstance(model.named_steps["classifier"], MLPClassifier)

    def test_model_actually_predicts(self) -> None:
        """End-to-end: trained MLP must produce valid probabilities on
        unseen rows. Catches a future regression where the model is
        stored but fit_transform was never called."""
        ledger = _ledger_with(_binary_dataset())
        asyncio.run(
            fit_mlp(
                ledger,
                FitMLPParams(dataset="dataset", target_col="target"),
            )
        )

        async def _predict() -> np.ndarray:
            model = await ledger.get("model")
            x_test = pd.DataFrame(
                {
                    "x0": np.linspace(-2, 2, 10),
                    "x1": np.linspace(-2, 2, 10),
                }
            )
            return model.predict_proba(x_test)

        proba = asyncio.run(_predict())
        assert proba.shape == (10, 2)
        # Rows sum to 1 (probabilities)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


class TestFitMLPGuards:
    def test_rejects_regression_target(self) -> None:
        ledger = _ledger_with(_regression_dataset())
        result = asyncio.run(
            fit_mlp(
                ledger,
                FitMLPParams(dataset="dataset", target_col="target"),
            )
        )
        assert "classification-only" in result.message.lower()

    def test_handles_category_dtype_columns(self) -> None:
        """Category-dtype columns must be encoded to integer codes
        upstream (same path fit_logistic_regression uses). Without
        that, MLPClassifier would crash on category dtype."""
        ledger = _ledger_with(_dataset_with_category())
        result = asyncio.run(
            fit_mlp(
                ledger,
                FitMLPParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "MLPClassifier" in result.message


class TestFitMLPParamOverrides:
    def test_user_params_reach_mlp(self) -> None:
        """User-supplied params override the defaults, important for
        Tuning so the agent can search wider/deeper architectures."""
        ledger = _ledger_with(_binary_dataset())
        asyncio.run(
            fit_mlp(
                ledger,
                FitMLPParams(
                    dataset="dataset",
                    target_col="target",
                    params={"hidden_layer_sizes": (32,), "alpha": 0.01},
                ),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        model = asyncio.run(_read())
        clf = model.named_steps["classifier"]
        assert clf.get_params()["hidden_layer_sizes"] == (32,)
        assert clf.get_params()["alpha"] == 0.01
