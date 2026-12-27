"""Tests for the create_formula_column tool.

Filed as a request_new_tool by the 2026-05-22-11-03-53 F1 pit-stop
run after trying to build compound-normalized TyreLife per the
README's domain hint:

    TyreLife / (20*Compound_SOFT + 30*Compound_MEDIUM + 42*Compound_HARD
                + 35*Compound_INTERMEDIATE + 15*Compound_WET)

create_interaction_term only handles two-column binary ops, so this
multi-column-with-scalars expression had no path through the tool
surface. The new tool evaluates arbitrary arithmetic formulas via
pandas.DataFrame.eval (safe, no function calls).
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd

from governor_ds_tools.schemas import CreateFormulaColumnParams
from governor_ds_tools.tools.feature_eng import create_formula_column
from governor_mcp_kit.ledger import StateLedger


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


async def _get(ledger: StateLedger) -> pd.DataFrame:
    return await ledger.get("dataset")


def test_simple_two_column_ratio() -> None:
    df = pd.DataFrame({"a": [10.0, 20.0, 30.0], "b": [2.0, 4.0, 5.0]})
    ledger = _ledger_with(df)
    result = asyncio.run(
        create_formula_column(
            ledger,
            CreateFormulaColumnParams(
                dataset="dataset",
                output_name="ratio",
                formula="a / b",
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    assert out["ratio"].tolist() == [5.0, 5.0, 6.0]


def test_compound_normalized_tyre_life_pattern() -> None:
    """The exact failure mode from the 2026-05-22 F1 run, a weighted
    sum across one-hot columns in the denominator."""
    df = pd.DataFrame(
        {
            "TyreLife": [10.0, 20.0, 25.0, 30.0, 5.0],
            "Compound_SOFT": [1, 0, 0, 0, 1],
            "Compound_MEDIUM": [0, 1, 0, 0, 0],
            "Compound_HARD": [0, 0, 1, 1, 0],
            "Compound_INTERMEDIATE": [0, 0, 0, 0, 0],
            "Compound_WET": [0, 0, 0, 0, 0],
        }
    )
    ledger = _ledger_with(df)
    formula = (
        "TyreLife / (20*Compound_SOFT + 30*Compound_MEDIUM "
        "+ 42*Compound_HARD + 35*Compound_INTERMEDIATE "
        "+ 15*Compound_WET)"
    )
    result = asyncio.run(
        create_formula_column(
            ledger,
            CreateFormulaColumnParams(
                dataset="dataset",
                output_name="compound_norm_tyre_life",
                formula=formula,
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    # Row 0: TyreLife=10, denom=20 (SOFT) -> 0.5
    # Row 1: 20 / 30 (MEDIUM) -> 0.666...
    # Row 2: 25 / 42 (HARD) -> 0.595...
    # Row 3: 30 / 42 (HARD) -> 0.714...
    # Row 4: 5 / 20 (SOFT) -> 0.25
    expected = [0.5, 20 / 30, 25 / 42, 30 / 42, 0.25]
    assert np.allclose(out["compound_norm_tyre_life"].tolist(), expected)


def test_supports_exponents_and_parentheses() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})
    ledger = _ledger_with(df)
    asyncio.run(
        create_formula_column(
            ledger,
            CreateFormulaColumnParams(
                dataset="dataset",
                output_name="result",
                formula="(x + y) ** 2 - x * y",
            ),
        )
    )
    out = asyncio.run(_get(ledger))
    # (1+4)^2 - 1*4 = 25 - 4 = 21
    # (2+5)^2 - 2*5 = 49 - 10 = 39
    # (3+6)^2 - 3*6 = 81 - 18 = 63
    assert out["result"].tolist() == [21.0, 39.0, 63.0]


def test_backtick_quoted_column_with_spaces() -> None:
    df = pd.DataFrame({"LapTime (s)": [85.0, 91.0, 105.0], "TyreLife": [10, 20, 30]})
    ledger = _ledger_with(df)
    result = asyncio.run(
        create_formula_column(
            ledger,
            CreateFormulaColumnParams(
                dataset="dataset",
                output_name="laptime_per_lap",
                formula="`LapTime (s)` / TyreLife",
            ),
        )
    )
    assert "Error:" not in result.message
    out = asyncio.run(_get(ledger))
    assert out["laptime_per_lap"].tolist() == [8.5, 91 / 20, 3.5]


def test_divide_by_zero_produces_nan_and_warning() -> None:
    df = pd.DataFrame({"a": [10.0, 20.0, 30.0], "b": [0.0, 2.0, 0.0]})
    ledger = _ledger_with(df)
    result = asyncio.run(
        create_formula_column(
            ledger,
            CreateFormulaColumnParams(
                dataset="dataset",
                output_name="ratio",
                formula="a / b",
            ),
        )
    )
    assert "Error:" not in result.message
    assert "NaN" in result.message
    assert "impute_nulls" in result.message
    out = asyncio.run(_get(ledger))
    assert pd.isna(out["ratio"].iloc[0])
    assert out["ratio"].iloc[1] == 10.0
    assert pd.isna(out["ratio"].iloc[2])


class TestValidation:
    def test_rejects_empty_formula(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="",
                ),
            )
        )
        assert "Error:" in result.message
        assert "empty" in result.message.lower()

    def test_rejects_existing_output_name(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0], "out": [0.0, 0.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="a + 1",
                ),
            )
        )
        assert "Error:" in result.message
        assert "already exists" in result.message

    def test_rejects_unknown_column(self) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="a + missing_column",
                ),
            )
        )
        assert "Error:" in result.message
        assert "missing_column" in result.message

    def test_rejects_disallowed_token_import(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="a + __import__('os')",
                ),
            )
        )
        assert "Error:" in result.message
        assert "disallowed" in result.message.lower()

    def test_rejects_lambda(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="(lambda x: x)(a)",
                ),
            )
        )
        assert "Error:" in result.message
        assert "disallowed" in result.message.lower()

    def test_rejects_assignment(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="a = 5",
                ),
            )
        )
        assert "Error:" in result.message

    def test_rejects_walrus_assignment(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="(x := a + 1)",
                ),
            )
        )
        assert "Error:" in result.message

    def test_rejects_constant_only_formula(self) -> None:
        """A formula that references no columns produces a scalar
        result that doesn't fit the dataset's length, surface it as
        a user-facing error rather than silently broadcasting."""
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="out",
                    formula="2 + 3",
                ),
            )
        )
        assert "Error:" in result.message
        assert "any columns" in result.message


class TestComparisonOperators:
    """The 2026-05-23-18-33 F1 run was rejected on
    ``(Compound == 0)`` and ``(RaceProgress >= 0.25)``. The ``=``
    disallowed-token guard was too broad and rejected every comparison
    operator. Comparisons must work, they're how the LLM builds
    indicator features in pandas.eval (e.g. ``(x > 5) * weight``)."""

    def test_equality_allowed(self) -> None:
        df = pd.DataFrame({"Compound": [0, 1, 2, 0, 4]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="is_soft",
                    formula="Compound == 0",
                ),
            )
        )
        assert "Error" not in result.message
        out = asyncio.run(_get(ledger))
        # bool result, agent multiplies it with weights downstream.
        assert list(out["is_soft"]) == [True, False, False, True, False]

    def test_inequality_allowed(self) -> None:
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="not_two",
                    formula="x != 2",
                ),
            )
        )
        assert "Error" not in result.message

    def test_gte_allowed(self) -> None:
        # The actual failing call from the 2026-05-23-18-33 run.
        df = pd.DataFrame({"RaceProgress": [0.1, 0.3, 0.5, 0.7, 0.9]})
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="pit_window",
                    formula="(RaceProgress >= 0.25) * (RaceProgress <= 0.65)",
                ),
            )
        )
        assert "Error" not in result.message
        out = asyncio.run(_get(ledger))
        # 1 when 0.25 ≤ x ≤ 0.65, else 0. The middle three rows qualify.
        assert list(out["pit_window"]) == [0, 1, 1, 0, 0]

    def test_compound_match_pattern(self) -> None:
        # The other failing call: piecewise selection across compounds.
        df = pd.DataFrame(
            {
                "TyreLife": [10.0, 10.0, 10.0, 10.0, 10.0],
                "Compound": [0, 1, 2, 3, 4],
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            create_formula_column(
                ledger,
                CreateFormulaColumnParams(
                    dataset="dataset",
                    output_name="NormalizedTyreLife",
                    formula=(
                        "TyreLife / (20*(Compound == 0) + 30*(Compound == 1) "
                        "+ 42*(Compound == 2) + 35*(Compound == 3) "
                        "+ 15*(Compound == 4))"
                    ),
                ),
            )
        )
        assert "Error" not in result.message
        out = asyncio.run(_get(ledger))
        # row 0: TyreLife/20=0.5; row 1: /30=0.333...; row 2: /42=0.238...
        assert out["NormalizedTyreLife"].iloc[0] == 0.5
        assert abs(out["NormalizedTyreLife"].iloc[1] - 10 / 30) < 1e-9
