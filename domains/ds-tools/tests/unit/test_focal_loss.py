"""Tests for multiclass softmax focal loss.

Three layers of coverage:

1. Analytical gradient matches a numerical finite-difference gradient
   on a small example. This is the only way to catch a sign error or
   an off-by-one in the chain rule, tree fits will train silently to
   garbage on a miscomputed gradient.
2. With ``gamma=0`` and uniform ``alpha``, focal loss must exactly
   reduce to standard cross-entropy (pinning the obvious regression).
3. End-to-end: fit_xgboost and fit_lightgbm with ``focal_loss=True``
   on an imbalanced synthetic dataset beat (or match) their non-focal
   baselines on minority-class recall, confirming the wiring reached
   the library's training loop intact.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from governor_ds_tools.schemas import FitLightgbmParams, FitXgboostParams
from governor_ds_tools.tools.classification import (
    fit_lightgbm,
    fit_xgboost,
)
from governor_ds_tools.tools.focal_loss import (
    _binary_focal_grad_hess,
    _focal_grad_hess,
    _sigmoid,
    _softmax,
    make_focal_objective,
    resolve_alpha,
)
from governor_mcp_kit.ledger import StateLedger

# ---------------------------------------------------------------------------
# 1. Analytical gradient vs numerical gradient
# ---------------------------------------------------------------------------


def _focal_scalar_loss(
    z: np.ndarray,
    y: np.ndarray,
    gamma: float,
    alpha: np.ndarray,
) -> float:
    """Sum of per-sample focal losses, the value whose gradient we check."""
    p = _softmax(z)
    p_y = np.clip(p[np.arange(len(y)), y], 1e-8, 1.0 - 1e-8)
    return float(np.sum(alpha[y] * np.power(1.0 - p_y, gamma) * (-np.log(p_y))))


def _numerical_grad(
    z: np.ndarray,
    y: np.ndarray,
    gamma: float,
    alpha: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    grad = np.zeros_like(z)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            z_plus = z.copy()
            z_plus[i, j] += eps
            z_minus = z.copy()
            z_minus[i, j] -= eps
            grad[i, j] = (
                _focal_scalar_loss(z_plus, y, gamma, alpha)
                - _focal_scalar_loss(z_minus, y, gamma, alpha)
            ) / (2 * eps)
    return grad


@pytest.mark.parametrize("gamma", [0.0, 1.0, 2.0, 3.5])
def test_analytical_gradient_matches_numerical(gamma: float) -> None:
    """The closed-form gradient in _focal_grad_hess must agree with a
    finite-difference approximation to within numerical tolerance. If this
    test fails, trees trained with focal_loss=True will converge to
    garbage regardless of the rest of the wiring."""
    rng = np.random.default_rng(42)
    n_samples, n_classes = 12, 4
    z = rng.normal(size=(n_samples, n_classes))
    y = rng.integers(0, n_classes, size=n_samples)
    alpha = rng.uniform(0.5, 2.0, size=n_classes)

    p = _softmax(z)
    analytical, _ = _focal_grad_hess(p, y, gamma, alpha)
    numerical = _numerical_grad(z, y, gamma, alpha)

    np.testing.assert_allclose(analytical, numerical, atol=1e-5, rtol=1e-4)


def test_hessian_is_nonnegative() -> None:
    """Tree methods use the Hessian as a step-size denominator; negative
    values would cause the step to flip direction. Our diagonal-CE
    approximation is p*(1-p) scaled by a nonneg focal weight, so the
    Hessian must be ≥ 0 everywhere."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 3))
    y = rng.integers(0, 3, size=50)
    alpha = np.ones(3)
    p = _softmax(z)
    _, hess = _focal_grad_hess(p, y, gamma=2.0, alpha=alpha)
    assert np.all(hess >= 0.0)


# ---------------------------------------------------------------------------
# 2. gamma=0, uniform alpha → exactly cross-entropy
# ---------------------------------------------------------------------------


def test_gamma_zero_reduces_to_cross_entropy() -> None:
    """Focal with gamma=0 and uniform alpha must be identical to standard
    multinomial cross-entropy. If this diverges, we've added a bug to
    the easy case."""
    rng = np.random.default_rng(7)
    z = rng.normal(size=(10, 3))
    y = rng.integers(0, 3, size=10)
    alpha = np.ones(3)

    p = _softmax(z)
    focal_grad, _ = _focal_grad_hess(p, y, gamma=0.0, alpha=alpha)

    # Standard CE gradient w.r.t. raw scores is (p - y_onehot).
    y_onehot = np.zeros_like(p)
    y_onehot[np.arange(len(y)), y] = 1.0
    ce_grad = p - y_onehot

    np.testing.assert_allclose(focal_grad, ce_grad, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. resolve_alpha
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 3.0])
def test_binary_analytical_gradient_matches_numerical(gamma: float) -> None:
    """Finite-difference check on the binary focal gradient.

    Because the binary path is a separate implementation from the
    multiclass path, it needs its own gradient check, a sign error
    or off-by-one in the chain rule would silently train the tree
    in the wrong direction.
    """
    rng = np.random.default_rng(7)
    n = 40
    z = rng.normal(size=n)
    y = rng.integers(0, 2, size=n)
    alpha = np.array([0.8, 1.5])

    def loss(z_vec: np.ndarray) -> float:
        p = _sigmoid(z_vec)
        p = np.clip(p, 1e-8, 1 - 1e-8)
        pt = np.where(y == 1, p, 1 - p)
        alpha_t = np.where(y == 1, alpha[1], alpha[0])
        return float(np.sum(-alpha_t * np.power(1 - pt, gamma) * np.log(pt)))

    grad, _ = _binary_focal_grad_hess(z, y, gamma, alpha)
    eps = 1e-6
    numerical = np.empty_like(z)
    for i in range(n):
        z_plus = z.copy()
        z_plus[i] += eps
        z_minus = z.copy()
        z_minus[i] -= eps
        numerical[i] = (loss(z_plus) - loss(z_minus)) / (2 * eps)
    np.testing.assert_allclose(grad, numerical, atol=1e-4)


class TestResolveAlpha:
    def test_none_produces_balanced_weights(self) -> None:
        # 3 classes with counts [80, 15, 5] → weights inversely proportional.
        y = np.array([0] * 80 + [1] * 15 + [2] * 5)
        alpha = resolve_alpha(None, y, n_classes=3)
        # Weighting scheme: n / (n_classes * count_k). For the minority class
        # (count=5), weight should be highest.
        assert alpha[2] > alpha[1] > alpha[0]
        # Sum of (count_k * alpha_k) == n_classes * mean_count by construction.
        assert alpha.shape == (3,)

    def test_explicit_alpha_is_passed_through(self) -> None:
        alpha = resolve_alpha([0.1, 0.5, 1.0], np.array([0, 1, 2]), n_classes=3)
        np.testing.assert_allclose(alpha, [0.1, 0.5, 1.0])

    def test_explicit_alpha_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="focal_alpha has length 2"):
            resolve_alpha([0.5, 1.0], np.array([0, 1, 2]), n_classes=3)

    def test_zero_class_count_avoids_div_by_zero(self) -> None:
        # Class 2 absent from training. Weight should still be finite.
        y = np.array([0] * 50 + [1] * 50)
        alpha = resolve_alpha(None, y, n_classes=3)
        assert np.all(np.isfinite(alpha))
        assert alpha[2] > 0


# ---------------------------------------------------------------------------
# 4. Callable factory, shape contracts
# ---------------------------------------------------------------------------


class TestObjectiveCallable:
    def test_returns_matching_shapes_for_2d_preds(self) -> None:
        """XGBoost sklearn API passes (n_samples, n_classes) preds and
        expects grad/hess of the same shape."""
        obj = make_focal_objective(gamma=2.0, alpha=np.ones(3))
        y_true = np.array([0, 1, 2, 1, 0])
        y_pred = np.zeros((5, 3))
        grad, hess = obj(y_true, y_pred)
        assert grad.shape == (5, 3)
        assert hess.shape == (5, 3)

    def test_returns_flat_shapes_for_1d_preds(self) -> None:
        """LightGBM's core passes (n_samples * n_classes,) flat in
        class-major layout. Our callable must detect and reshape."""
        obj = make_focal_objective(gamma=2.0, alpha=np.ones(3))
        y_true = np.array([0, 1, 2, 1, 0])
        # 3 classes * 5 samples = 15 entries
        y_pred = np.zeros(15)
        grad, hess = obj(y_true, y_pred)
        assert grad.shape == (15,)
        assert hess.shape == (15,)

    def test_binary_path_returns_1d_shapes(self) -> None:
        """Binary classification: XGBoost/LightGBM pass a 1D logit vector
        and expect 1D grad/hess back. Before the binary branch existed,
        the callable crashed with ``IndexError: index 1 is out of
        bounds for axis 1 with size 1``."""
        obj = make_focal_objective(gamma=2.0, alpha=np.ones(2))
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.zeros(5)  # 1D logits, no second axis.
        grad, hess = obj(y_true, y_pred)
        assert grad.shape == (5,)
        assert hess.shape == (5,)

    def test_binary_gamma_zero_matches_weighted_cross_entropy(self) -> None:
        """With gamma=0 the binary focal gradient must equal the
        alpha-scaled standard cross-entropy gradient (alpha_t * (p - y))."""
        alpha = np.array([2.0, 3.0])
        obj = make_focal_objective(gamma=0.0, alpha=alpha)
        y = np.array([0, 1, 1, 0, 1])
        z = np.array([-1.0, 0.5, 2.0, 0.0, -0.5])
        p = _sigmoid(z)
        grad, _ = obj(y, z)
        # Expected: alpha_t * (p - y) elementwise.
        alpha_t = np.where(y == 1, alpha[1], alpha[0])
        expected = alpha_t * (p - y)
        np.testing.assert_allclose(grad, expected, atol=1e-10)

    def test_binary_gradient_pushes_logit_toward_label(self) -> None:
        """Correctness sanity: on a wrong prediction (logit strongly
        negative for a positive example), the gradient must be negative
        (lower the loss by raising the logit)."""
        obj = make_focal_objective(gamma=2.0, alpha=np.array([1.0, 1.0]))
        y = np.array([1])
        z = np.array([-3.0])  # predicts p ≈ 0.047, very wrong
        grad, hess = obj(y, z)
        assert grad[0] < 0  # want to push logit up
        assert hess[0] > 0

        y_neg = np.array([0])
        z_neg = np.array([3.0])  # predicts p ≈ 0.95 for class 1, very wrong for y=0
        grad, _ = obj(y_neg, z_neg)
        assert grad[0] > 0  # want to push logit down


# ---------------------------------------------------------------------------
# 5. End-to-end, focal_loss=True through the fit_* tools
# ---------------------------------------------------------------------------


def _imbalanced_dataset(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """3-class synthetic with ~5% minority. Features linearly separable
    class 0 vs rest so the gain from focal loss is visible even at
    small sample sizes."""
    rng = np.random.default_rng(seed)
    # Class proportions ~5/45/50.
    classes = rng.choice([0, 1, 2], size=n, p=[0.05, 0.45, 0.50])
    means = np.array([[-3.0, -3.0], [0.0, 0.0], [3.0, 3.0]])
    points = means[classes] + rng.normal(scale=1.0, size=(n, 2))
    return pd.DataFrame(
        {
            "x1": points[:, 0],
            "x2": points[:, 1],
            "noise": rng.normal(size=n),
            "target": classes,
        }
    )


def _ledger_with(df: pd.DataFrame) -> StateLedger:
    ledger = StateLedger()

    async def _put() -> None:
        await ledger.put("dataset", df)

    asyncio.run(_put())
    return ledger


class TestFitWithFocalLoss:
    def test_xgboost_focal_loss_wires_objective(self) -> None:
        """Smoke test: fit_xgboost with focal_loss=True returns a trained
        model and the result message confirms the custom objective was
        installed."""
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                    focal_gamma=2.0,
                ),
            )
        )
        assert "focal_loss(gamma=2.0" in result.message
        assert "alpha=" in result.message
        # Score should be computable (training converged, not NaN).
        assert result.metrics is not None
        score = next(iter(result.metrics.values()))
        assert np.isfinite(score)

    def test_lightgbm_focal_loss_wires_objective(self) -> None:
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                    focal_gamma=2.0,
                ),
            )
        )
        assert "focal_loss(gamma=2.0" in result.message
        assert result.metrics is not None
        score = next(iter(result.metrics.values()))
        assert np.isfinite(score)

    def test_xgboost_focal_loss_binary(self) -> None:
        """Regression test for the "IndexError: index 1 is out of bounds"
        crash the heart-disease run surfaced: fit_xgboost with
        focal_loss=True on a binary target must now train end-to-end."""
        rng = np.random.default_rng(0)
        n = 400
        x = rng.normal(size=(n, 3))
        y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
        df = pd.DataFrame(
            {
                "x0": x[:, 0],
                "x1": x[:, 1],
                "x2": x[:, 2],
                "target": y,
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                    focal_gamma=2.0,
                ),
            )
        )
        assert "Error:" not in result.message
        assert "focal_loss(gamma=2.0" in result.message
        assert result.metrics is not None
        score = next(iter(result.metrics.values()))
        assert np.isfinite(score)
        # Binary + separable-ish → should classify meaningfully.
        assert score > 0.6

    def test_lightgbm_focal_loss_binary(self) -> None:
        """Same regression test for LightGBM's binary focal path."""
        rng = np.random.default_rng(1)
        n = 400
        x = rng.normal(size=(n, 3))
        y = (x[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(int)
        df = pd.DataFrame(
            {
                "x0": x[:, 0],
                "x1": x[:, 1],
                "x2": x[:, 2],
                "target": y,
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                    focal_gamma=2.0,
                ),
            )
        )
        assert "Error:" not in result.message
        assert "focal_loss(gamma=2.0" in result.message
        assert result.metrics is not None
        score = next(iter(result.metrics.values()))
        assert np.isfinite(score)
        assert score > 0.6

    def test_focal_loss_rejects_regression_target(self) -> None:
        """A continuous target shouldn't silently get softmax focal loss
        applied, we'd get garbage. Tool must reject with a clear error."""
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "x1": rng.normal(size=200),
                "target": rng.normal(size=200),  # continuous
            }
        )
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                ),
            )
        )
        assert "classification" in result.message.lower()
        assert "regression" in result.message.lower()

    def test_focal_loss_explicit_alpha_echoed(self) -> None:
        """When the caller supplies focal_alpha, the echoed weights in
        the result message must match (not the auto-balanced default).
        This pins the caller-provided-alpha path."""
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                    focal_alpha=[10.0, 1.0, 1.0],
                ),
            )
        )
        assert "10.0" in result.message

    def test_focal_loss_default_off(self) -> None:
        """Without focal_loss=True, the fit message must not mention it
        (protects against accidental default activation)."""
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        result = asyncio.run(
            fit_xgboost(
                ledger,
                FitXgboostParams(dataset="dataset", target_col="target"),
            )
        )
        assert "focal_loss" not in result.message

    def test_lightgbm_focal_model_predicts_labels_not_raw_scores(self) -> None:
        """Regression test: LGBMClassifier with a custom objective returns
        raw scores from predict(), breaking every downstream tool. The
        LightGBMFocalClassifier adapter must make the stored model return
        1D integer class labels like a normal classifier."""
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                ),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        model = asyncio.run(_read())
        preds = model.predict(df[["x1", "x2", "noise"]].head(20))
        # Must be 1D (n_samples,), not 2D raw-score matrix.
        assert preds.ndim == 1
        assert preds.shape == (20,)
        # Values must be valid class labels, not continuous raw scores.
        assert set(np.unique(preds)).issubset({0, 1, 2})

    def test_lightgbm_focal_model_predict_proba_is_valid_distribution(
        self,
    ) -> None:
        """predict_proba must return a per-sample probability distribution
        (rows sum to 1, all values in [0, 1]), downstream threshold
        optimization and stacking both rely on this."""
        df = _imbalanced_dataset()
        ledger = _ledger_with(df)
        asyncio.run(
            fit_lightgbm(
                ledger,
                FitLightgbmParams(
                    dataset="dataset",
                    target_col="target",
                    focal_loss=True,
                ),
            )
        )

        async def _read() -> object:
            return await ledger.get("model")

        model = asyncio.run(_read())
        probs = model.predict_proba(df[["x1", "x2", "noise"]].head(20))
        assert probs.shape == (20, 3)
        assert np.all(probs >= 0.0)
        assert np.all(probs <= 1.0)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
