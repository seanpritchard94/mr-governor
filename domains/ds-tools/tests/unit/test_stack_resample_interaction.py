"""Tests for the stack_models + resample interaction guards.

The 2026-05-25-23:16-38 F1 pit-stop run hit OOF/holdout gaps of 4-7pp
across three ``stack_models`` attempts because ``random_oversample``
had run upstream. Duplicates of the same minority row landed in both
train and val portions of every fold; the OOF predictions inflated
3-5pp over honest holdout; the agent (reasonably but wrongly) dropped
bases that scored low, never identifying the real cause as evaluation
dishonesty.

Two guards now address this:

(L1.1) ``reject_stack_if_resampled``: ``stack_models`` refuses outright
when ``_config_resampled`` is set in the ledger. The agent gets a
clear error explaining the leak path and how to proceed.

(L1.2) ``detect_leakage_signature``: when a stack runs (with or
without resample) and reports OOF/holdout, the result message
includes a WARNING line whenever the gap exceeds 3 standard errors
of the holdout sample. The agent sees the diagnostic next to the
score instead of interpreting low holdout as "bad bases."
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from governor_ds_tools.schemas import StackModelsParams
from governor_ds_tools.tools._helpers import detect_leakage_signature
from governor_ds_tools.tools.classification import stack_models
from governor_mcp_kit.ledger import StateLedger


def _binary_dataset(n: int = 800, minority_frac: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_pos = int(n * minority_frac)
    y = np.concatenate([np.ones(n_pos), np.zeros(n - n_pos)]).astype(int)
    rng.shuffle(y)
    x = rng.normal(size=(n, 3)) + y[:, None] * 0.5
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "target": y})


# ---------------------------------------------------------------------------
# (L1.1) Refusal when train_data was produced by resample
# ---------------------------------------------------------------------------


class TestStackRejectsResampled:
    def test_refuses_when_resample_config_present(self) -> None:
        """``stack_models`` must refuse when ``_config_resampled`` is set,
        regardless of which dataset_ref the caller passed. The 2026-05-25
        run hit this exact path: resample wrote train_data/test_data, the
        agent then called stack_models with dataset='dataset', and the
        existing ``reject_if_cv_on_resampled`` guard didn't fire because
        it only checks the explicit dataset_ref."""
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
            # The resample tool's signature: writes train_data / test_data
            # and sets _config_resampled. Simulate that state directly.
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                },
            )
            await ledger.put("train_data", df.iloc[:600].copy())
            await ledger.put("test_data", df.iloc[600:].copy())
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
        assert "Error" in msg
        # Error must explain the leak path so the agent can act.
        assert "random_oversample" in msg
        assert "OOF" in msg
        # Error must offer a remediation, not just refuse.
        assert "class_weight" in msg or "scale_pos_weight" in msg


class TestStackAllowedWithoutResample:
    def test_runs_normally_without_resample_config(self) -> None:
        """Sanity: without ``_config_resampled``, ``stack_models`` runs
        as before. Guards a regression where the refusal would fire on
        every call."""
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
        assert "Error" not in msg
        assert "Stacking ensemble built" in msg


# ---------------------------------------------------------------------------
# (L1.2) detect_leakage_signature heuristic
# ---------------------------------------------------------------------------


class TestDetectLeakageSignature:
    def test_returns_none_when_oof_holdout_close(self) -> None:
        """Tight gaps (within sampling noise) produce no warning, the
        common case when no leakage is present."""
        # 0.001 gap on a 10K-row holdout: SE ~= 0.01, 3*SE = 0.03, gap
        # well under threshold.
        result = detect_leakage_signature(
            oof_score=0.9460,
            holdout_score=0.9450,
            n_holdout=10_000,
            metric_name="roc_auc",
        )
        assert result is None

    def test_warns_when_gap_exceeds_threshold(self) -> None:
        """Large gap (3+ standard errors above the holdout) surfaces
        a diagnostic. The 2026-05-25 run hit 4-7pp gaps on an 88K
        holdout, SE ~0.003, so 4pp is roughly 12*SE, well past
        the 3*SE warning threshold."""
        result = detect_leakage_signature(
            oof_score=0.9700,
            holdout_score=0.9300,
            n_holdout=88_000,
            metric_name="roc_auc",
        )
        assert result is not None
        assert "WARNING" in result
        assert "OOF" in result
        # The warning steers the agent away from blaming bases.
        assert "bad base" in result.lower() or "do not drop a base" in result.lower()

    def test_lower_better_metric_direction(self) -> None:
        """For rmse / log_loss, 'OOF beats holdout' means OOF < holdout
        (lower is better). The direction-check must flip accordingly."""
        # OOF rmse 0.20, holdout rmse 0.30 on 10K rows, same suspicious
        # direction as AUC 0.97/0.93. Should warn.
        result = detect_leakage_signature(
            oof_score=0.20,
            holdout_score=0.30,
            n_holdout=10_000,
            metric_name="rmse",
        )
        assert result is not None
        assert "WARNING" in result

    def test_holdout_better_than_oof_does_not_warn(self) -> None:
        """The reverse direction (holdout > OOF for AUC) is "CV was
        pessimistic", usually fine, not a leak. Should NOT warn."""
        result = detect_leakage_signature(
            oof_score=0.9300,
            holdout_score=0.9700,
            n_holdout=88_000,
            metric_name="roc_auc",
        )
        assert result is None

    def test_tiny_holdout_returns_none(self) -> None:
        """Below n=100 the SE estimate itself is too noisy; the helper
        gives up rather than spam false warnings on small holdouts."""
        result = detect_leakage_signature(
            oof_score=0.97,
            holdout_score=0.50,
            n_holdout=50,
            metric_name="roc_auc",
        )
        assert result is None


# ---------------------------------------------------------------------------
# (Fix A) reject_stack_if_resampled doesn't false-positive after FE
# ---------------------------------------------------------------------------


class TestLiveStateCheck:
    """The 2026-05-26-19:35 F1 run kept getting stack_models refused even
    on Tuning visits where FE had mutated the dataset since the original
    resample. ``_config_resampled`` is sticky, set by resample, never
    cleared by anything else. Once FE invalidates ``train_data`` (column
    drift), ``load_or_split_train_test`` silently regenerates a fresh
    non-resampled split, but the sticky flag still triggered the refusal.

    The fix: when ``dataset_ref`` + ``target_col`` are provided, the L1
    guard ALSO checks whether the cached ``train_data`` is still
    column-compatible with the current dataset. Stale or absent ⇒ the
    cached resample doesn't apply to the live training data ⇒ no refusal.
    """

    def test_no_false_positive_when_train_data_is_stale(self) -> None:
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            # Original dataset (post-FE, with columns a, b, c, target).
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "c": range(200, 300),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # Pre-FE train_data: has only columns a, b, target, feature
            # drift, so this cached split is STALE relative to dataset.
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            # Sticky resample flag from a prior FE cycle.
            await ledger.put(
                "_config_resampled",
                {"method": "random_oversample", "source_dataset": "dataset"},
            )
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        # No refusal, the cached split is stale, so the live training
        # data the stack will use is fresh and non-resampled.
        assert msg is None

    def test_still_refuses_when_train_data_is_live(self) -> None:
        """When train_data IS column-compatible with the current dataset
        (resample is the live state), the refusal must still fire."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # train_data has the SAME feature columns, resample is live.
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {"method": "random_oversample", "source_dataset": "dataset"},
            )
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is not None
        assert "refused" in msg
        assert "random_oversample" in msg

    def test_legacy_callers_get_flag_only_behavior(self) -> None:
        """Callers that don't pass dataset_ref/target_col keep the
        pre-fix flag-only behavior. This protects any third-party
        helper that wraps stack_models against silent behavior change."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "_config_resampled",
                {"method": "smote", "source_dataset": "dataset"},
            )
            # No dataset_ref/target_col passed.
            return await reject_stack_if_resampled(ledger, "stack_models")

        msg = asyncio.run(_run())
        assert msg is not None
        assert "refused" in msg

    def test_no_refusal_when_no_resample_flag(self) -> None:
        """Sanity: flag-absent path returns None regardless of live-state
        check arguments."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is None


class TestRowCountTieBreaker:
    """Column-set equality alone can't distinguish "train_data is the
    resample output" from "fit_* wrote a fresh non-resampled split with
    the current dataset's column set." The 2026-05-26-19:35 F1 run would
    have hit this trap on its next iteration: FE iter 6 invalidated the
    cached resample, Modeling iter 7 fit_lightgbm wrote a fresh split
    back to train_data, and Tuning iter 8's stack_models call would have
    been refused under the column-only check despite the live training
    data being clean.

    The row-count tie-breaker compares ``len(train_data)`` to the
    ``train_rows_after`` figure recorded by the original resample call.
    A mismatch ⇒ train_data has been overwritten by a non-resample
    tool ⇒ the cached flag is stale ⇒ allow the stack.
    """

    def test_column_match_but_row_count_mismatch_allows_stack(self) -> None:
        """The realistic post-FE flow: resample wrote 562k rows; a later
        fresh fit overwrote train_data with the new 80/20 split's ~350k
        rows. Column sets match (fresh fit used current dataset), but
        row counts don't (resample inflated; fresh fit didn't)."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(1000),
                        "b": range(1000, 2000),
                        "target": [0, 1] * 500,
                    }
                ),
            )
            # Mimics a fit_* fresh-split write: 80% of 1000 = 800 rows,
            # same column set as dataset.
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(800),
                        "b": range(800, 1600),
                        "target": [0, 1] * 400,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(200),
                        "b": range(200, 400),
                        "target": [0, 1] * 100,
                    }
                ),
            )
            # Cached resample recorded 1500 rows (oversample inflated),
            # but train_data now has 800 → mismatch ⇒ flag stale.
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 1500,
                },
            )
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is None, (
            "row-count mismatch should allow stack; train_data has been "
            "overwritten by a non-resample tool"
        )

    def test_column_match_and_row_count_match_refuses(self) -> None:
        """The genuine live-resample case: train_data row count equals
        what resample recorded. Refuse to protect against OOF leak."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(160),
                        "b": range(160, 320),  # inflated
                        "target": [0, 1] * 80,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 160,  # matches train_data length
                },
            )
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is not None
        assert "refused" in msg

    def test_missing_train_rows_after_falls_back_to_refuse(self) -> None:
        """Defensive: if the resample config doesn't record
        train_rows_after (older runs, truncated state), we can't do the
        row-count check. Fall back to refusal, safer than silently
        allowing a possibly-leaky stack."""
        from governor_ds_tools.tools._helpers import (
            reject_stack_if_resampled,
        )

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            # No train_rows_after field, can't tie-break.
            await ledger.put(
                "_config_resampled",
                {"method": "smote", "source_dataset": "dataset"},
            )
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is not None
        assert "refused" in msg


class TestConfigResampledInvariant:
    """Fix D: ``load_or_split_train_test`` clears ``_config_resampled``
    whenever it produces a fresh (non-resample) split.

    The flag is supposed to be true iff the current ``train_data`` is the
    output of a ``resample()`` call. Without Fix D the flag is sticky
    forever once set, leading to false-positive L1 refusals downstream
    (the 2026-05-26-19:35 F1 run hit this three times). The invariant
    is now maintained from both sides: ``resample()`` sets the flag,
    ``load_or_split_train_test`` clears it when a non-resample split
    is returned to a caller that's about to overwrite ``train_data``.
    """

    def test_clears_flag_on_fresh_stale_split(self) -> None:
        """Column-drifted train_data → fresh_stale split → flag cleared.

        Simulates the FE-mutated dataset case: train_data exists from a
        prior resample but its column set has drifted from dataset.
        load_or_split detects stale, returns a fresh split, and clears
        the flag so downstream stack_models doesn't false-refuse."""
        import asyncio

        import pandas as pd

        from governor_ds_tools.tools._helpers import (
            load_or_split_train_test,
        )
        from governor_mcp_kit.ledger import StateLedger

        async def _run() -> dict[str, object]:
            ledger = StateLedger()
            # Dataset has a, b, c. Pre-existing train_data has only a, b:
            # column drift simulates a post-resample FE that added c.
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "c": range(200, 300),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 100,
                },
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            config_after = await ledger.get("_config_resampled")
            return {"status": split.split_status, "config": config_after}

        result = asyncio.run(_run())
        assert result["status"] == "fresh_stale"
        # Tombstone written, guard treats None as "no resample state."
        assert result["config"] is None

    def test_clears_flag_on_fresh_no_prior_split(self) -> None:
        """No train_data at all → fresh_no_prior → flag cleared.

        Edge case: agent calls a fit_* on a brand-new dataset where
        resample never ran. The flag shouldn't exist anyway, but if it
        does (stale from a prior workflow or test fixture), Fix D
        clears it defensively."""
        import asyncio

        import pandas as pd

        from governor_ds_tools.tools._helpers import (
            load_or_split_train_test,
        )
        from governor_mcp_kit.ledger import StateLedger

        async def _run() -> dict[str, object]:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # No train_data / test_data yet.
            await ledger.put(
                "_config_resampled",
                {"method": "smote", "source_dataset": "dataset"},
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            config_after = await ledger.get("_config_resampled")
            return {"status": split.split_status, "config": config_after}

        result = asyncio.run(_run())
        assert result["status"] == "fresh_no_prior"
        assert result["config"] is None

    def test_preserves_flag_on_reused_split(self) -> None:
        """Live resample state → load_or_split reuses, flag preserved.

        This is the case where stack_models MUST refuse. The cached split
        column-matches dataset (no FE mutation since resample) → load_or_split
        returns 'reused' → flag stays set → L1 guard refuses correctly."""
        import asyncio

        import pandas as pd

        from governor_ds_tools.tools._helpers import (
            load_or_split_train_test,
        )
        from governor_mcp_kit.ledger import StateLedger

        async def _run() -> dict[str, object]:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # Same column set → load_or_split should reuse.
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(80),
                        "b": range(80, 160),
                        "target": [0, 1] * 40,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 80,
                },
            )
            split = await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            config_after = await ledger.get("_config_resampled")
            return {"status": split.split_status, "config": config_after}

        result = asyncio.run(_run())
        assert result["status"] == "reused"
        # Flag preserved when resample is live.
        assert isinstance(result["config"], dict)
        assert result["config"].get("method") == "random_oversample"

    def test_l1_guard_allows_after_invariant_clearance(self) -> None:
        """End-to-end: after a fresh-stale split clears the flag,
        reject_stack_if_resampled allows the stack (no flag → no refusal).

        This is the principled fix that makes Fix C's row-count
        tie-breaker unnecessary in the common case, the flag itself
        no longer lies."""
        import asyncio

        import pandas as pd

        from governor_ds_tools.tools._helpers import (
            load_or_split_train_test,
            reject_stack_if_resampled,
        )
        from governor_mcp_kit.ledger import StateLedger

        async def _run() -> str | None:
            ledger = StateLedger()
            await ledger.put(
                "dataset",
                pd.DataFrame(
                    {
                        "a": range(100),
                        "b": range(100, 200),
                        "c": range(200, 300),
                        "target": [0, 1] * 50,
                    }
                ),
            )
            # train_data has stale columns (no 'c' yet).
            await ledger.put(
                "train_data",
                pd.DataFrame(
                    {
                        "a": range(160),
                        "b": range(160, 320),  # resampled
                        "target": [0, 1] * 80,
                    }
                ),
            )
            await ledger.put(
                "test_data",
                pd.DataFrame(
                    {
                        "a": range(20),
                        "b": range(20, 40),
                        "target": [0, 1] * 10,
                    }
                ),
            )
            await ledger.put(
                "_config_resampled",
                {
                    "method": "random_oversample",
                    "source_dataset": "dataset",
                    "train_rows_after": 160,
                },
            )
            # Fit-* would call load_or_split first; this is the moment
            # the flag gets cleared.
            await load_or_split_train_test(
                ledger,
                "dataset",
                "target",
                caller="test",
            )
            # Now stack_models runs its L1 check, flag should be None.
            return await reject_stack_if_resampled(
                ledger,
                "stack_models",
                dataset_ref="dataset",
                target_col="target",
            )

        msg = asyncio.run(_run())
        assert msg is None, "L1 guard should allow after Fix D cleared the flag"
