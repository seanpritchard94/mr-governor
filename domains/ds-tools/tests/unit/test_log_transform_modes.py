"""Tests for log_transform's negative-value handling.

The 23:51 heart-disease run's tool_requests captured
``clip_before_log_transform``, the LLM needed log_transform to work
on columns like ``oldpeak`` (min=-2.6) without silently producing
NaN/-inf. The tool now exposes three explicit modes.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import LogTransformParams
from governor_ds_tools.tools.feature_eng import log_transform
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


async def _get(ledger: StateLedger) -> pd.DataFrame:
    return await ledger.get("dataset")


class TestLogTransformRawMode:
    def test_rejects_column_with_values_at_or_below_minus_one(self) -> None:
        df = pd.DataFrame({"oldpeak": [-2.6, 0.0, 1.5, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            log_transform(
                ledger,
                LogTransformParams(dataset="dataset", columns=["oldpeak"]),
            )
        )
        assert "Error:" in result.message
        assert "oldpeak" in result.message
        assert "signed" in result.message  # hints at the fix

    def test_passes_non_negative_columns(self) -> None:
        df = pd.DataFrame({"chol": [100.0, 200.0, 300.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            log_transform(
                ledger,
                LogTransformParams(dataset="dataset", columns=["chol"]),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        expected = np.log1p([100.0, 200.0, 300.0])
        np.testing.assert_allclose(out["chol"], expected)


class TestLogTransformClipNonneg:
    def test_negatives_collapse_to_zero_output(self) -> None:
        df = pd.DataFrame({"x": [-2.6, -1.0, 0.0, 1.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            log_transform(
                ledger,
                LogTransformParams(
                    dataset="dataset",
                    columns=["x"],
                    mode="clip_nonneg",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # log1p(0) = 0 for negative inputs; log1p(0) = 0 for the 0 input;
        # log1p(1) = ln2; log1p(3) = ln4.
        expected = np.array([0.0, 0.0, 0.0, np.log1p(1.0), np.log1p(3.0)])
        np.testing.assert_allclose(out["x"], expected)


class TestLogTransformSigned:
    def test_preserves_sign_and_monotonic(self) -> None:
        df = pd.DataFrame({"oldpeak": [-2.6, -0.5, 0.0, 0.5, 2.6]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            log_transform(
                ledger,
                LogTransformParams(
                    dataset="dataset",
                    columns=["oldpeak"],
                    mode="signed",
                ),
            )
        )
        assert "Error:" not in result.message
        out = asyncio.run(_get(ledger))
        # sign * log1p(abs): -log1p(2.6), -log1p(0.5), 0, log1p(0.5), log1p(2.6)
        vals = out["oldpeak"].to_numpy()
        assert vals[0] < vals[1] < vals[2] == 0.0 < vals[3] < vals[4]
        assert vals[0] == -vals[4]  # symmetric about 0
        assert not np.isnan(vals).any()
        assert not np.isinf(vals).any()

    def test_signed_equals_log1p_on_nonneg_region(self) -> None:
        df = pd.DataFrame({"x": [0.0, 1.0, 10.0]})
        ledger = _ledger_with(df)
        asyncio.run(
            log_transform(
                ledger,
                LogTransformParams(dataset="dataset", columns=["x"], mode="signed"),
            )
        )
        out = asyncio.run(_get(ledger))
        expected = np.log1p([0.0, 1.0, 10.0])
        np.testing.assert_allclose(out["x"], expected)


def test_inverse_mode_unaffected_by_mode_param() -> None:
    """The inverse path (expm1) doesn't care about mode."""
    df = pd.DataFrame({"x": [np.log1p(2.0), np.log1p(5.0)]})
    ledger = _ledger_with(df)
    result = asyncio.run(
        log_transform(
            ledger,
            LogTransformParams(
                dataset="dataset",
                columns=["x"],
                inverse=True,
                mode="signed",
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    np.testing.assert_allclose(out["x"], [2.0, 5.0])
