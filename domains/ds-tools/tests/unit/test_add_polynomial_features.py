"""Tests for add_polynomial_features, bulk PolynomialFeatures wrapper.

Requested 7+ times across the 2026-04 heart-disease and CLTV runs;
the LLM kept reaching for the bulk equivalent of repeated
create_interaction_term + create_formula_column calls.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import AddPolynomialFeaturesParams
from governor_ds_tools.tools.feature_eng import add_polynomial_features
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


def _numeric_dataset(n_rows: int = 100, n_cols: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    cols = {f"x{i}": rng.normal(0, 1, n_rows) for i in range(n_cols)}
    return pd.DataFrame(cols)


class TestPolynomialFeaturesShape:
    def test_degree_2_full_creates_squares_and_pairwise(self) -> None:
        df = _numeric_dataset(n_cols=3)
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["x0", "x1", "x2"],
                    degree=2,
                    interaction_only=False,
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        # 3 squares + 3 pairs = 6 new columns
        assert "x0_pow_2" in out.columns
        assert "x0_x_x1" in out.columns
        assert "x0_x_x2" in out.columns
        assert "x1_x_x2" in out.columns

    def test_degree_2_interaction_only_drops_squares(self) -> None:
        df = _numeric_dataset(n_cols=3)
        ledger = _ledger_with(df)

        async def _go() -> list[str]:
            await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["x0", "x1", "x2"],
                    degree=2,
                    interaction_only=True,
                ),
            )
            return list((await ledger.get("dataset")).columns)

        cols = asyncio.run(_go())
        # Pairs present
        assert "x0_x_x1" in cols
        # Squares absent (interaction_only)
        assert "x0_pow_2" not in cols
        assert "x1_pow_2" not in cols

    def test_values_match_sklearn_directly(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 3.0, 4.0]})
        ledger = _ledger_with(df)

        async def _go() -> pd.DataFrame:
            await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["a", "b"],
                    degree=2,
                ),
            )
            return await ledger.get("dataset")

        out = asyncio.run(_go())
        # a^2: [1, 4, 9]
        np.testing.assert_allclose(out["a_pow_2"], [1.0, 4.0, 9.0])
        # b^2: [4, 9, 16]
        np.testing.assert_allclose(out["b_pow_2"], [4.0, 9.0, 16.0])
        # a*b: [2, 6, 12]
        np.testing.assert_allclose(out["a_x_b"], [2.0, 6.0, 12.0])


class TestPolynomialFeaturesGuards:
    def test_explosion_guard_blocks_overlarge_call(self) -> None:
        # degree=3 on 10 cols = comb(13,3)-1-10 = 286-11 = 275 new cols
        # Drop max_new_features to a tight cap to force the refusal.
        df = _numeric_dataset(n_cols=10)
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=[f"x{i}" for i in range(10)],
                    degree=3,
                    max_new_features=50,
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "max_new_features=50" in msg

    def test_requires_at_least_two_columns(self) -> None:
        df = _numeric_dataset(n_cols=1)
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["x0"],
                    degree=2,
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "Error" in msg
        assert "at least 2 columns" in msg

    def test_refuses_non_numeric_inputs(self) -> None:
        df = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0],
                "cat": ["x", "y", "z"],
            }
        )
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["a", "cat"],
                    degree=2,
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "non-numeric" in msg
        assert "cat" in msg

    def test_missing_columns_error(self) -> None:
        df = _numeric_dataset(n_cols=2)
        ledger = _ledger_with(df)

        async def _go() -> str:
            result = await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["x0", "missing"],
                    degree=2,
                ),
            )
            return result.message

        msg = asyncio.run(_go())
        assert "['missing'] not found" in msg


class TestPolynomialFeaturesRowCount:
    def test_row_count_preserved(self) -> None:
        df = _numeric_dataset(n_rows=250, n_cols=4)
        ledger = _ledger_with(df)

        async def _go() -> int:
            await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=["x0", "x1", "x2", "x3"],
                    degree=2,
                ),
            )
            return len(await ledger.get("dataset"))

        assert asyncio.run(_go()) == 250


class TestPolynomialFeaturesParametrized:
    @pytest.mark.parametrize(
        ("n_cols", "degree", "interaction_only", "expected_new"),
        [
            (3, 2, False, 6),  # 3 squares + 3 pairs
            (3, 2, True, 3),  # 3 pairs only
            (4, 2, False, 10),  # 4 squares + 6 pairs
            (3, 3, True, 4),  # 3 pairs + 1 triple = 4
        ],
    )
    def test_expected_new_column_count(
        self,
        n_cols: int,
        degree: int,
        interaction_only: bool,
        expected_new: int,
    ) -> None:
        df = _numeric_dataset(n_cols=n_cols)
        ledger = _ledger_with(df)

        async def _go() -> int:
            before = set((await ledger.get("dataset")).columns)
            await add_polynomial_features(
                ledger,
                AddPolynomialFeaturesParams(
                    dataset="dataset",
                    columns=[f"x{i}" for i in range(n_cols)],
                    degree=degree,
                    interaction_only=interaction_only,
                ),
            )
            after = set((await ledger.get("dataset")).columns)
            return len(after - before)

        assert asyncio.run(_go()) == expected_new
