"""Tests for cross-run OOF loading with pred-only models.

When a prior run's models have a different OOF ``row_id_hash`` (because
FE mutations caused a re-split), ``_load_prior_run_oofs`` should still
load their pred arrays if the pred hash matches.  These "pred-only"
models contribute to the blended submission even though they can't
participate in meta-learner fitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from governor_ds_tools.tools.classification import (
    _load_prior_run_oofs,
)


def _noop_progress(msg: str) -> None:
    pass


@pytest.fixture
def prior_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create two prior-run OOF directories.

    Run A: iter1 has matching OOF hash, iter2 has different OOF hash
           but matching pred hash.
    Run B: non-iterated models with matching OOF hash.
    """
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"

    ref_hash = "aaa"
    different_hash = "bbb"
    pred_hash = "ppp"
    n_oof = 100
    n_pred = 50

    # --- Run A: multi-iteration run ---
    run_a = results / "run-a" / "oofs"
    run_a.mkdir(parents=True)

    manifest_a = {
        "models": {
            "fit_lgbm_iter1": {
                "n_rows": n_oof,
                "row_id_hash": ref_hash,
                "has_proba": True,
                "n_pred_rows": n_pred,
                "pred_row_id_hash": pred_hash,
            },
            "fit_lgbm_iter2": {
                "n_rows": n_oof,
                "row_id_hash": different_hash,
                "has_proba": True,
                "n_pred_rows": n_pred,
                "pred_row_id_hash": pred_hash,
            },
            "fit_cb_iter2": {
                "n_rows": n_oof,
                "row_id_hash": different_hash,
                "has_proba": True,
                "n_pred_rows": n_pred,
                "pred_row_id_hash": pred_hash,
            },
            "fit_lgbm_iter3": {
                "n_rows": n_oof,
                "row_id_hash": different_hash,
                "has_proba": True,
                "n_pred_rows": n_pred,
                "pred_row_id_hash": "wrong_pred_hash",
            },
        },
    }
    (run_a / "manifest.json").write_text(json.dumps(manifest_a))

    rng = np.random.default_rng(42)
    proba_oof = rng.random((n_oof, 2))
    proba_oof = proba_oof / proba_oof.sum(axis=1, keepdims=True)
    proba_pred = rng.random((n_pred, 2))
    proba_pred = proba_pred / proba_pred.sum(axis=1, keepdims=True)

    for slug in ("fit_lgbm_iter1", "fit_lgbm_iter2", "fit_cb_iter2", "fit_lgbm_iter3"):
        np.save(run_a / f"{slug}_y_proba.npy", proba_oof)
        np.save(run_a / f"{slug}_pred_proba.npy", proba_pred)

    # --- Run B: matching OOF hash ---
    run_b = results / "run-b" / "oofs"
    run_b.mkdir(parents=True)
    manifest_b = {
        "models": {
            "fit_lgbm": {
                "n_rows": n_oof,
                "row_id_hash": ref_hash,
                "has_proba": True,
                "n_pred_rows": n_pred,
                "pred_row_id_hash": pred_hash,
            },
        },
    }
    (run_b / "manifest.json").write_text(json.dumps(manifest_b))
    np.save(run_b / "fit_lgbm_y_proba.npy", proba_oof)
    np.save(run_b / "fit_lgbm_pred_proba.npy", proba_pred)

    return results


def test_oof_matched_models_load(prior_runs: Path) -> None:
    """Models with matching OOF hash appear in oof_pairs."""
    oof, pred, _pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
    )
    oof_names = [n for n, _ in oof]
    assert "run-a/fit_lgbm_iter1" in oof_names
    assert "run-b/fit_lgbm" in oof_names
    assert len(oof) == 2
    assert len(pred) == 2


def test_pred_only_models_load(prior_runs: Path) -> None:
    """Models with mismatched OOF hash but matching pred hash appear
    in pred_only_pairs."""
    _, _, pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
    )
    pred_only_names = [n for n, _ in pred_only]
    assert "run-a/fit_lgbm_iter2" in pred_only_names
    assert "run-a/fit_cb_iter2" in pred_only_names
    assert len(pred_only) == 2


def test_wrong_pred_hash_excluded(prior_runs: Path) -> None:
    """Models whose pred hash doesn't match are excluded entirely."""
    oof, pred, pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
    )
    all_names = [n for n, _ in oof] + [n for n, _ in pred] + [n for n, _ in pred_only]
    assert "run-a/fit_lgbm_iter3" not in all_names


def test_no_pred_ref_skips_pred_only(prior_runs: Path) -> None:
    """When ref_pred_n_rows/ref_pred_hash are None, no pred-only models
    are loaded (backwards-compatible with non-competition datasets)."""
    _, _, pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
    )
    assert len(pred_only) == 0


def test_current_names_dedup(prior_runs: Path) -> None:
    """Models already in current_names are excluded from all categories."""
    oof, _, pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=["run-a/fit_lgbm_iter1", "run-a/fit_lgbm_iter2"],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
    )
    all_names = [n for n, _ in oof] + [n for n, _ in pred_only]
    assert "run-a/fit_lgbm_iter1" not in all_names
    assert "run-a/fit_lgbm_iter2" not in all_names


def test_exclude_dir_skips_current_run(prior_runs: Path) -> None:
    """The current run's own results dir is not re-loaded as a prior run.

    Without the exclusion, the incrementally persisted OOFs of the
    running session matched their own in-ledger twins and every current
    model entered the meta-learner twice (the 2026-06-11 s6e5 run's
    "108 meta-learner models" were 54 models counted double).
    """
    oof, pred, pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
        exclude_dir=str(prior_runs / "run-a"),
    )
    all_names = [n for n, _ in oof] + [n for n, _ in pred] + [n for n, _ in pred_only]
    assert not any(n.startswith("run-a/") for n in all_names)
    # run-b is untouched by the exclusion.
    assert "run-b/fit_lgbm" in [n for n, _ in oof]


def test_prior_runs_are_found_beside_the_current_run_on_the_run_store(
    prior_runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the container the results tree is on the run store, not under the
    working directory (1.9): the scan looks beside the current run's directory."""
    elsewhere = tmp_path / "workdir"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    oof, _pred, _pred_only = _load_prior_run_oofs(
        ref_n_rows=100,
        ref_hash="aaa",
        is_cls=True,
        current_names=[],
        progress=_noop_progress,
        ref_pred_n_rows=50,
        ref_pred_hash="ppp",
        exclude_dir=str(prior_runs / "run-current"),
    )
    assert "run-b/fit_lgbm" in [n for n, _ in oof]
