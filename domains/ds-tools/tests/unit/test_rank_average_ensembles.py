"""Tests for rank_average_ensembles, the 5th-place s6e5 finishing trick.

logit_stack and hill_climb_ensemble combine the same base OOFs by
different mechanisms (learned linear weights vs greedy selection);
rank-averaging their holdout outputs smooths the residual disagreement.
The contract under test:

1. logit_stack / hill_climb_ensemble persist their own holdout outputs
   under ``logit_stack_oof`` / ``hill_climb_oof`` (previously discarded)
   so this tool has inputs.
2. The tool rank-averages the OOF positive-class columns, scores via the
   configured metric, and stores ``rank_average_pred`` from the paired
   ``{name}_pred`` arrays.
3. Best-model tracking is updated with ``fit_tool='rank_average_ensembles'``.
4. Error paths: missing OOF key, mismatched holdout y.
5. Lifecycle registration: Tuning only, both classification and
   regression goals.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from governor_ds_tools.schemas import RankAverageEnsemblesParams
from governor_ds_tools.tools.classification import (
    rank_average_ensembles,
)
from governor_mcp_kit.ledger import StateLedger


def _make_ledger() -> StateLedger:
    return StateLedger()


def _put(ledger: StateLedger, key: str, value: Any) -> None:
    async def _go() -> None:
        await ledger.put(key, value)

    asyncio.run(_go())


def _get(ledger: StateLedger, key: str) -> Any:
    async def _go() -> Any:
        return await ledger.get(key)

    return asyncio.run(_go())


def _proba_2col(pos: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - pos, pos])


def _seed_classification_ledger(
    n: int = 200,
    *,
    with_preds: bool = True,
) -> tuple[StateLedger, np.ndarray]:
    """Two synthetic ensemble OOFs over the same holdout y.

    Both are noisy views of the true signal so the rank average should
    be a competent ranker (AUC well above 0.5).
    """
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 1, n)
    y = (signal > 0).astype(int)
    p1 = 1 / (1 + np.exp(-(signal + rng.normal(0, 0.8, n))))
    p2 = 1 / (1 + np.exp(-(signal + rng.normal(0, 0.8, n))))

    ledger = _make_ledger()
    _put(ledger, "_config_target_metric", "roc_auc")
    _put(ledger, "logit_stack_oof", {"y_test": y, "y_proba": _proba_2col(p1)})
    _put(ledger, "hill_climb_oof", {"y_test": y, "y_proba": _proba_2col(p2)})
    if with_preds:
        n_pred = 50
        q1 = rng.uniform(0, 1, n_pred)
        q2 = rng.uniform(0, 1, n_pred)
        _put(ledger, "logit_stack_pred", _proba_2col(q1))
        _put(ledger, "hill_climb_pred", _proba_2col(q2))
    return ledger, y


def _run(ledger: StateLedger, **kwargs: Any) -> Any:
    params = RankAverageEnsemblesParams(target_col="target", **kwargs)
    return asyncio.run(rank_average_ensembles(ledger, params))


class TestHappyPath:
    def test_scores_and_stores_rank_average_pred(self) -> None:
        ledger, _y = _seed_classification_ledger()
        result = _run(ledger)
        assert "Error" not in result.message
        assert "roc_auc" in result.metrics
        # Both inputs are informative rankers; the rank average must be too.
        assert result.metrics["roc_auc"] > 0.8
        # Paired unlabeled-test arrays rank-averaged and stored.
        assert "rank_average_pred" in result.message
        rank_pred = _get(ledger, "rank_average_pred")
        assert rank_pred.shape[0] == 50
        # Ranks live in (0, 1].
        assert float(np.max(rank_pred)) <= 1.0
        assert float(np.min(rank_pred)) > 0.0

    def test_message_warns_ranks_are_not_probabilities(self) -> None:
        ledger, _y = _seed_classification_ledger()
        result = _run(ledger)
        assert "not calibrated probabilities" in result.message.lower()

    def test_updates_best_model_tracking(self) -> None:
        ledger, _y = _seed_classification_ledger()
        result = _run(ledger)
        assert "Error" not in result.message
        best_config = _get(ledger, "_best_config")
        assert best_config["model"]["fit_tool"] == "rank_average_ensembles"
        bundle = _get(ledger, "rank_average_ensembles")
        assert bundle["rank_average_of"] == ["logit_stack", "hill_climb"]

    def test_rank_average_matches_manual_computation(self) -> None:
        from scipy.stats import rankdata

        ledger, y = _seed_classification_ledger(with_preds=False)
        oof1 = _get(ledger, "logit_stack_oof")["y_proba"]
        oof2 = _get(ledger, "hill_climb_oof")["y_proba"]
        n = len(y)
        expected_pos = np.mean(
            [rankdata(oof1[:, 1]) / n, rankdata(oof2[:, 1]) / n],
            axis=0,
        )
        from sklearn.metrics import roc_auc_score

        expected_auc = roc_auc_score(y, expected_pos)
        result = _run(ledger)
        assert result.metrics["roc_auc"] == pytest.approx(expected_auc, abs=1e-6)

    def test_missing_preds_is_a_note_not_an_error(self) -> None:
        ledger, _y = _seed_classification_ledger(with_preds=False)
        result = _run(ledger)
        assert "Error" not in result.message
        assert "no unlabeled-test predictions" in result.message
        with pytest.raises(KeyError):
            _get(ledger, "rank_average_pred")


class TestErrorPaths:
    def test_missing_oof_key_names_the_tool_to_run(self) -> None:
        ledger = _make_ledger()
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 50)
        _put(
            ledger,
            "logit_stack_oof",
            {
                "y_test": y,
                "y_proba": _proba_2col(rng.uniform(0, 1, 50)),
            },
        )
        result = _run(ledger)
        assert "Error" in result.message
        assert "hill_climb_oof" in result.message
        assert "hill_climb_ensemble" in result.message

    def test_mismatched_holdout_y_is_rejected(self) -> None:
        ledger = _make_ledger()
        rng = np.random.default_rng(0)
        y1 = rng.integers(0, 2, 50)
        y2 = 1 - y1  # same shape, different labels
        _put(
            ledger,
            "logit_stack_oof",
            {
                "y_test": y1,
                "y_proba": _proba_2col(rng.uniform(0, 1, 50)),
            },
        )
        _put(
            ledger,
            "hill_climb_oof",
            {
                "y_test": y2,
                "y_proba": _proba_2col(rng.uniform(0, 1, 50)),
            },
        )
        result = _run(ledger)
        assert "Error" in result.message
        assert "mismatch" in result.message

    def test_fewer_than_two_ensembles_is_rejected(self) -> None:
        ledger = _make_ledger()
        result = _run(ledger, ensembles=["logit_stack"])
        assert "Error" in result.message
        assert "at least 2" in result.message


class TestMixedSchemaOofs:
    def test_proba_plus_pred_mix_does_not_crash(self) -> None:
        """cls detection requires y_proba on ALL oofs; when one ensemble
        fell back to y_pred (e.g. a base model without predict_proba)
        while the other stored y_proba, the regression branch must rank
        the proba ensemble's positive-class column instead of raising
        KeyError on the missing 'y_pred'."""
        rng = np.random.default_rng(0)
        n = 100
        signal = rng.normal(0, 1, n)
        y = (signal > 0).astype(int)
        pos = 1 / (1 + np.exp(-signal))
        ledger = _make_ledger()
        _put(ledger, "_config_target_metric", "roc_auc")
        _put(ledger, "logit_stack_oof", {"y_test": y, "y_proba": _proba_2col(pos)})
        _put(ledger, "hill_climb_oof", {"y_test": y, "y_pred": pos + rng.normal(0, 0.1, n)})
        result = _run(ledger)
        assert "Error" not in result.message
        assert "roc_auc" in result.metrics


class TestBundleConsumerGuards:
    """When the rank_average bundle wins best-model tracking, the
    downstream consumers must return an actionable error instead of
    crashing on a dict (the same contract hill_climb bundles have)."""

    @staticmethod
    def _bundle() -> dict[str, Any]:
        return {
            "rank_average_of": ["logit_stack", "hill_climb"],
            "is_classification": True,
        }

    def _ledger_with_bundle_and_split(self) -> StateLedger:
        import pandas as pd

        ledger = _make_ledger()
        _put(ledger, "best_model", self._bundle())
        _put(
            ledger,
            "test_data",
            pd.DataFrame(
                {
                    "x0": [0.1, 0.2, 0.3, 0.4],
                    "target": [0, 1, 0, 1],
                }
            ),
        )
        return ledger

    def test_calc_metrics_rejects_bundle_cleanly(self) -> None:
        from governor_ds_tools.schemas import CalcMetricsParams
        from governor_ds_tools.tools.evaluation import calc_metrics

        ledger = self._ledger_with_bundle_and_split()
        result = asyncio.run(
            calc_metrics(
                ledger,
                CalcMetricsParams(model="best_model", target_col="target"),
            )
        )
        assert "Error" in result.message
        assert "rank_average_ensembles" in result.message
        assert "rank_average_pred" in result.message

    def test_eval_report_rejects_bundle_cleanly(self) -> None:
        from governor_ds_tools.schemas import EvalReportParams
        from governor_ds_tools.tools.evaluation import eval_report

        ledger = self._ledger_with_bundle_and_split()
        result = asyncio.run(
            eval_report(
                ledger,
                EvalReportParams(model="best_model", target_col="target"),
            )
        )
        assert "Error" in result.message
        assert "rank_average_ensembles" in result.message

    def test_train_final_model_rejects_bundle_cleanly(self) -> None:
        import pandas as pd

        from governor_ds_tools.schemas import TrainFinalModelParams
        from governor_ds_tools.tools.classification import (
            train_final_model,
        )

        ledger = self._ledger_with_bundle_and_split()
        _put(
            ledger,
            "dataset",
            pd.DataFrame(
                {
                    "x0": [0.1, 0.2, 0.3, 0.4] * 5,
                    "target": [0, 1, 0, 1] * 5,
                }
            ),
        )
        result = asyncio.run(
            train_final_model(
                ledger,
                TrainFinalModelParams(
                    model="best_model",
                    dataset="dataset",
                    target_col="target",
                ),
            )
        )
        assert "Error" in result.message
        assert "rank_average_ensembles" in result.message


def test_logit_stack_and_hill_climb_persist_their_oofs() -> None:
    """Source-level guard: the producing tools must put the
    ``*_oof`` keys this tool consumes (they used to discard them)."""
    import inspect

    from governor_ds_tools.tools import classification as cls_module

    logit_src = inspect.getsource(cls_module.logit_stack)
    assert '"logit_stack_oof"' in logit_src
    hill_src = inspect.getsource(cls_module.hill_climb_ensemble)
    assert '"hill_climb_oof"' in hill_src
