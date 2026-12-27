"""Tests for the fit_tabm tool, PyTabKit TabM via the RealMLP subprocess path.

fit_tabm reuses fit_realmlp's subprocess isolation (TabM also trains
through PyTorch Lightning, so the libomp/asyncio hazard is identical).
The contract under test:

1. The worker's ``estimator`` payload key selects TabM_D_Classifier,
   and, critically, DEFAULTS to RealMLP when absent, so payloads and
   wrapper instances pickled by prior runs keep refitting/predicting.
2. ``_RealMLPSubprocessModel`` carries the estimator choice through
   sklearn clone/get_params, with the same prior-pickle fallback.
3. The fit_tabm tool wires the 5th-place-notebook defaults, stores
   ``model_tabm``, and routes through best-model tracking.
4. Lifecycle registration: classification Modeling + Tuning only
   (TabM is classification-only; regression must not see it).

The real pytabkit fit is NOT exercised here for the same reason as in
``test_realmlp_subprocess.py``, Lightning SIGSEGVs under pytest on
macOS ARM. Worker-level estimator selection is tested by injecting
fake ``torch``/``pytabkit`` modules; tool-level plumbing by stubbing
the subprocess helpers.
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import FitTabMParams
from governor_ds_tools.tools import classification as cls_module
from governor_ds_tools.tools.classification import (
    _RealMLPSubprocessModel,
    fit_tabm,
)
from governor_mcp_kit.ledger import StateLedger

# ---------------------------------------------------------------------------
# Worker-level estimator selection (fake torch/pytabkit, in-process)
# ---------------------------------------------------------------------------


class _FakeEstimatorBase:
    """Records ctor kwargs and the fit call; picklable stand-in."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def fit(self, x: Any, y: Any) -> _FakeEstimatorBase:
        self.fitted_ = True
        return self


class FakeRealMLP(_FakeEstimatorBase):
    pass


class FakeTabM(_FakeEstimatorBase):
    pass


def _install_fake_torch_and_pytabkit(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_pytabkit = types.ModuleType("pytabkit")
    fake_pytabkit.RealMLP_TD_Classifier = FakeRealMLP  # type: ignore[attr-defined]  # a stand-in module
    fake_pytabkit.TabM_D_Classifier = FakeTabM  # type: ignore[attr-defined]  # a stand-in module
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "pytabkit", fake_pytabkit)


def _run_fit_payload(payload: dict[str, Any], tmp_path: Any) -> Any:
    # GOVERNOR's worker subprocess is gone (decision record 0005): the same
    # fit now runs in process, in the kit's child job.
    return cls_module._run_realmlp_worker(
        payload=payload, mode="fit", label="test", progress=lambda _msg: None
    )


def _tiny_xy() -> tuple[pd.DataFrame, pd.Series]:
    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]})
    y = pd.Series([0, 1, 0, 1])
    return x, y


def test_worker_defaults_to_realmlp_when_estimator_key_absent(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Payloads pickled by prior runs predate the ``estimator`` key:
    they must keep fitting RealMLP, not error or silently switch."""
    _install_fake_torch_and_pytabkit(monkeypatch)
    x, y = _tiny_xy()
    model = _run_fit_payload(
        {"x_train": x, "y_train": y, "realmlp_params": {"n_cv": 1}},
        tmp_path,
    )
    assert isinstance(model, FakeRealMLP)
    assert model.fitted_


def test_worker_selects_tabm_when_requested(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch_and_pytabkit(monkeypatch)
    x, y = _tiny_xy()
    model = _run_fit_payload(
        {
            "x_train": x,
            "y_train": y,
            "realmlp_params": {"tabm_k": 32, "n_cv": 1},
            "estimator": "tabm",
        },
        tmp_path,
    )
    assert isinstance(model, FakeTabM)
    assert model.kwargs["tabm_k"] == 32
    assert model.fitted_


def test_worker_explicit_realmlp_still_selects_realmlp(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch_and_pytabkit(monkeypatch)
    x, y = _tiny_xy()
    model = _run_fit_payload(
        {
            "x_train": x,
            "y_train": y,
            "realmlp_params": {},
            "estimator": "realmlp",
        },
        tmp_path,
    )
    assert isinstance(model, FakeRealMLP)


# ---------------------------------------------------------------------------
# Wrapper estimator plumbing (clone contract + prior-pickle fallback)
# ---------------------------------------------------------------------------


class TestWrapperEstimatorParam:
    def test_get_params_carries_estimator(self) -> None:
        m = _RealMLPSubprocessModel(
            realmlp_params={"n_cv": 1},
            estimator="tabm",
        )
        assert m.get_params() == {
            "realmlp_params": {"n_cv": 1},
            "estimator": "tabm",
        }

    def test_sklearn_clone_preserves_estimator(self) -> None:
        from sklearn.base import clone

        m = _RealMLPSubprocessModel(
            realmlp_params={"tabm_k": 8},
            estimator="tabm",
        )
        cloned = clone(m)
        assert cloned.estimator == "tabm"
        assert cloned.realmlp_params == {"tabm_k": 8}

    def test_prior_pickle_without_estimator_attr_falls_back_to_realmlp(
        self,
    ) -> None:
        """Instances unpickled from runs that predate the ``estimator``
        param have no instance attribute, the class-level default must
        resolve them to 'realmlp' so refit/predict paths are unchanged."""
        m = _RealMLPSubprocessModel(realmlp_params={"n_cv": 1})
        # Simulate the pre-TabM pickle: __init__ never ran with an
        # estimator arg, so the instance dict has no such key.
        del m.__dict__["estimator"]
        assert m.estimator == "realmlp"
        assert m.get_params()["estimator"] == "realmlp"

    def test_refit_sends_estimator_in_payload(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The clone-then-refit path (train_final_model / stack_models)
        must forward the estimator choice to the worker."""
        captured: dict[str, Any] = {}

        def fake_worker(*, payload: Any, mode: str, label: str, progress: Any) -> Any:
            captured["payload"] = payload
            captured["label"] = label
            return FakeTabM()

        monkeypatch.setattr(cls_module, "_run_realmlp_worker", fake_worker)
        x, y = _tiny_xy()
        m = _RealMLPSubprocessModel(realmlp_params={"n_cv": 1}, estimator="tabm")
        m.fit(x, y)
        assert captured["payload"]["estimator"] == "tabm"
        assert "fit_tabm" in captured["label"]


# ---------------------------------------------------------------------------
# fit_tabm tool plumbing (subprocess helpers stubbed)
# ---------------------------------------------------------------------------


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _setup() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_setup())
    return ledger


def _binary_dataset(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, n)
    x1 = rng.normal(0, 1, n)
    target = ((x0 + x1) > 0).astype(int)
    return pd.DataFrame({"x0": x0, "x1": x1, "target": target})


def _stub_subprocess_helpers(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the fit/predict subprocess helpers with an in-process
    LogisticRegression so the tool's plumbing runs end-to-end without
    torch. Returns a dict capturing what the fit helper received."""
    from sklearn.linear_model import LogisticRegression

    captured: dict[str, Any] = {}

    async def fake_fit(
        *,
        x_train: Any,
        y_train: Any,
        realmlp_params: dict[str, Any],
        progress: Any,
        estimator: str = "realmlp",
        label: str = "fit_realmlp",
    ) -> Any:
        captured["realmlp_params"] = realmlp_params
        captured["estimator"] = estimator
        captured["label"] = label
        # Ctor kwargs like arch_type aren't LogisticRegression's; the
        # stand-in only needs predict/predict_proba/classes_.
        return LogisticRegression().fit(x_train, y_train)

    def fake_predict(*, model: Any, x: Any, kind: str, progress: Any) -> Any:
        return model.predict(x) if kind == "label" else model.predict_proba(x)

    monkeypatch.setattr(cls_module, "_fit_realmlp_in_subprocess", fake_fit)
    monkeypatch.setattr(cls_module, "_predict_realmlp_in_subprocess", fake_predict)
    return captured


class TestFitTabMTool:
    def test_stores_model_tabm_with_notebook_defaults(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = _stub_subprocess_helpers(monkeypatch)
        ledger = _ledger_with(_binary_dataset())
        result = asyncio.run(
            fit_tabm(
                ledger,
                FitTabMParams(dataset="dataset", target_col="target"),
            )
        )
        assert "Error" not in result.message
        assert "model_tabm" in result.message
        # 5th-place-notebook defaults reach the worker payload.
        assert captured["estimator"] == "tabm"
        assert captured["label"] == "fit_tabm"
        p = captured["realmlp_params"]
        assert p["arch_type"] == "tabm-mini"
        assert p["tabm_k"] == 32
        assert p["n_blocks"] == 3
        assert p["n_epochs"] == 40
        assert p["patience"] == 4
        assert p["batch_size"] == 512
        assert p["n_cv"] == 1

        async def _read() -> Any:
            return await ledger.get("model_tabm")

        model = asyncio.run(_read())
        assert isinstance(model, _RealMLPSubprocessModel)
        assert model.estimator == "tabm"

    def test_user_params_override_defaults(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = _stub_subprocess_helpers(monkeypatch)
        ledger = _ledger_with(_binary_dataset())
        asyncio.run(
            fit_tabm(
                ledger,
                FitTabMParams(
                    dataset="dataset",
                    target_col="target",
                    n_cv=5,
                    params={"tabm_k": 8, "n_epochs": 10},
                ),
            )
        )
        p = captured["realmlp_params"]
        assert p["tabm_k"] == 8
        assert p["n_epochs"] == 10
        assert p["n_cv"] == 5
        # Untouched defaults survive the merge.
        assert p["arch_type"] == "tabm-mini"

    def test_rejects_regression_target(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _stub_subprocess_helpers(monkeypatch)
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "x0": rng.normal(0, 1, 100),
                "target": rng.normal(0, 1, 100),
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_tabm(
                ledger,
                FitTabMParams(dataset="dataset", target_col="target"),
            )
        )
        assert "classification-only" in result.message
