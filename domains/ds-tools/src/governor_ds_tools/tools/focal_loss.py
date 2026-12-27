"""Multiclass softmax focal loss objective for LightGBM and XGBoost.

Focal loss, Lin et al., "Focal Loss for Dense Object Detection" (2017), is
cross-entropy re-weighted by ``(1 - p_y)^gamma``, where ``p_y`` is the
predicted probability of the true class. Correctly-classified examples
(p_y close to 1) receive near-zero loss contribution; the training signal
concentrates on the examples the model currently gets wrong.

On severely imbalanced classification problems this typically outperforms
SMOTE + class weighting for gradient-boosted trees, because it modifies
the training objective directly rather than synthesising neighbours of
already-scarce minority samples (which trees don't benefit from much:
SMOTE just places more points in regions the decision boundary already
covers).

Both LightGBM and XGBoost expose a callable ``objective`` parameter in
their sklearn APIs. Recent versions pass predictions to the callable as
``(n_samples, n_classes)`` and expect ``(grad, hess)`` of the same shape.
This module builds that callable from the scalar focusing parameter
``gamma`` and a per-class weight vector ``alpha``.

Math (multiclass, softmax-based):

    p = softmax(z)                       # model probabilities
    L = -alpha_y * (1 - p_y)^gamma * log(p_y)
    dL/dp_y = alpha_y * [gamma * (1 - p_y)^(gamma-1) * log(p_y)
                         - (1 - p_y)^gamma / p_y]
    dL/dz_j = (dL/dp_y) * p_y * (delta_yj - p_j)

Hessian uses the standard cross-entropy diagonal ``p_j * (1 - p_j)``
scaled by the focal weight ``alpha_y * (1 - p_y)^gamma``. Tree methods
use the Hessian only for step-size; small approximation error on the
off-diagonal is well-tolerated and avoids an ``O(n_classes^2)`` pass.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

# Clip p_y away from exact 0 / 1 so ``log(p_y)`` and ``1/p_y`` stay finite.
_EPS = 1e-8


def _softmax(z: NDArray[Any]) -> NDArray[Any]:
    """Numerically-stable row-wise softmax over a ``(n, k)`` score matrix."""
    z_shifted = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return cast("NDArray[Any]", exp_z / exp_z.sum(axis=1, keepdims=True))


def _sigmoid(z: NDArray[Any]) -> NDArray[Any]:
    """Numerically-stable sigmoid over a 1D logit vector."""
    # Branch on sign to avoid ``exp`` overflow in either tail.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    neg_exp = np.exp(z[~pos])
    out[~pos] = neg_exp / (1.0 + neg_exp)
    return out


def _binary_focal_grad_hess(
    z: NDArray[Any],
    y: NDArray[Any],
    gamma: float,
    alpha: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Gradient and Hessian of *binary* focal loss w.r.t. the raw logit.

    XGBoost / LightGBM pass a 1D logit vector for binary objectives,
    not a 2D probability matrix, the multiclass path's softmax
    indexing crashes with ``IndexError: index 1 is out of bounds``.
    This computes gradients directly in logit space using the
    sigmoid link.

    Math:
        p = sigmoid(z)
        pt = p if y=1 else 1-p
        L = -alpha_t * (1 - pt)^gamma * log(pt)
        dL/dz = dL/dpt * dpt/dz
              = alpha_t * [gamma * (1-pt)^(gamma-1) * log(pt)
                           - (1-pt)^gamma / pt] * (2y-1) * p(1-p)

    The Hessian approximation matches the multiclass path: the
    standard CE diagonal ``p(1-p)`` scaled by the focal weight
    ``alpha_t * (1-pt)^gamma``. Tree methods use ``hess`` only for
    step sizing; the approximation is well-behaved away from
    saturation and avoids the brittle second-derivative chain near
    ``pt=1``.
    """
    p = np.clip(_sigmoid(z), _EPS, 1.0 - _EPS)
    y_float = y.astype(float)
    pt = np.where(y_float == 1.0, p, 1.0 - p)
    # alpha is length-2: [weight for class 0, weight for class 1].
    alpha_t = np.where(y_float == 1.0, alpha[1], alpha[0])

    one_minus_pt = 1.0 - pt
    log_pt = np.log(pt)

    d_loss_d_pt = alpha_t * (
        gamma * np.power(one_minus_pt, gamma - 1) * log_pt - np.power(one_minus_pt, gamma) / pt
    )
    d_pt_d_z = (2.0 * y_float - 1.0) * p * (1.0 - p)
    grad = d_loss_d_pt * d_pt_d_z

    focal_weight = alpha_t * np.power(one_minus_pt, gamma)
    hess = focal_weight * p * (1.0 - p)

    return grad, hess


def _focal_grad_hess(
    p: NDArray[Any],
    y: NDArray[Any],
    gamma: float,
    alpha: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Gradient and diagonal Hessian of multiclass focal loss w.r.t. raw scores.

    Parameters
    ----------
    p : ``(n_samples, n_classes)`` softmax probabilities.
    y : ``(n_samples,)`` integer class labels in ``[0, n_classes)``.
    gamma : focusing parameter. 0 → standard cross-entropy; 2 is the paper default.
    alpha : ``(n_classes,)`` per-class weights (set to 1s for uniform).

    Returns
    -------
    grad, hess : both ``(n_samples, n_classes)`` in the same layout the
        LightGBM / XGBoost sklearn custom objective contracts expect.
    """
    n_samples = p.shape[0]
    rows = np.arange(n_samples)

    # p_y: probability the model assigned to the true class
    p_y = np.clip(p[rows, y], _EPS, 1.0 - _EPS)
    alpha_y = alpha[y]

    one_minus_py = 1.0 - p_y
    log_py = np.log(p_y)

    # dL/dp_y, both terms are ≤ 0 when p_y is underconfident on the true
    # class, which is what drives the gradient to raise p_y toward 1.
    d_loss_d_py = alpha_y * (
        gamma * np.power(one_minus_py, gamma - 1) * log_py - np.power(one_minus_py, gamma) / p_y
    )

    # dL/dz_j = (dL/dp_y) * p_y * (delta_yj - p_j)
    y_onehot = np.zeros_like(p)
    y_onehot[rows, y] = 1.0
    grad = (d_loss_d_py * p_y)[:, None] * (y_onehot - p)

    # Hessian diagonal: standard CE form p_j*(1-p_j), scaled by the focal
    # weight so step size stays commensurate with the gradient.
    focal_weight = alpha_y * np.power(one_minus_py, gamma)
    hess = focal_weight[:, None] * p * (1.0 - p)

    return grad, hess


def resolve_alpha(
    alpha: list[float] | None,
    y_train: NDArray[Any],
    n_classes: int,
) -> NDArray[Any]:
    """Produce a length-``n_classes`` weight vector.

    ``None`` → balanced weights derived from class frequencies in
    ``y_train`` (``n_samples / (n_classes * count_k)``, the standard
    "balanced" scheme). Explicit list → validated and passed through.
    """
    if alpha is None:
        counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
        # Replace zero counts with 1 to avoid div-by-zero on unseen classes.
        counts = np.where(counts == 0, 1.0, counts)
        return len(y_train) / (n_classes * counts)  # type: ignore[no-any-return]  # numpy's division result is untyped
    if len(alpha) != n_classes:
        msg = (
            f"focal_alpha has length {len(alpha)} but there are {n_classes} "
            f"classes. Pass one weight per class, in sorted label order, or "
            f"omit the parameter to use balanced weights."
        )
        raise ValueError(msg)
    return np.asarray(alpha, dtype=float)


class LightGBMFocalClassifier:
    """Adapter that makes a focal-trained LGBMClassifier behave as a
    standard sklearn classifier for downstream tools.

    LightGBM 4.x's ``LGBMClassifier.predict()`` returns raw scores (not
    argmax'd class labels) when a custom objective is set, it warns
    ``"Cannot compute class probabilities or labels due to the usage of
    customized objective function. Returning raw scores instead."`` and
    then does exactly that. Every tool downstream (``calc_metrics``,
    ``optimize_threshold``, ``blend_models``, ``stack_models``) assumes
    ``predict`` returns labels and ``predict_proba`` returns a probability
    matrix, so the raw-score return breaks the whole rest of the pipeline.

    This adapter owns the raw model, overrides ``predict`` and
    ``predict_proba`` to apply the missing softmax/argmax, and forwards
    every other attribute to the underlying model. It's the minimum
    surgery that keeps the focal-trained model composable with the rest
    of the modeling toolkit. XGBoost does not have this issue, its
    sklearn wrapper argmaxes internally, so there's no equivalent
    adapter on that side.
    """

    def __init__(self, model: Any, classes: NDArray[Any]) -> None:
        self._model = model
        # Keep the concrete class label array so ``predict`` can return
        # the original string/int labels rather than 0-indexed positions.
        self._classes = np.asarray(classes)

    def predict_proba(self, x: Any) -> NDArray[Any]:
        raw = np.asarray(self._model.predict(x, raw_score=True))
        # Binary focal returns 1D logits; wrap into the 2-column
        # probability matrix the rest of the pipeline expects.
        # Multiclass returns 2D raw scores, which softmax turns into
        # per-class probabilities.
        if raw.ndim == 1:
            p1 = _sigmoid(raw)
            return np.stack([1.0 - p1, p1], axis=1)
        return _softmax(raw)

    def predict(self, x: Any) -> NDArray[Any]:
        idx = np.argmax(self.predict_proba(x), axis=1)
        return self._classes[idx]

    def score(self, x: Any, y: Any) -> float:
        # sklearn's default ``.score`` routes through ``self.predict``, but
        # because the underlying LGBMClassifier's ``predict`` is broken
        # under a custom objective, we must recompute here using the
        # adapter's own ``predict`` to avoid ``.score`` falling back to the
        # raw 2D score matrix and tripping accuracy_score's shape check.
        from sklearn.metrics import accuracy_score

        return float(accuracy_score(y, self.predict(x)))

    def __getattr__(self, name: str) -> Any:
        # Forward anything we didn't override to the underlying model
        # (feature_importances_, booster_, n_classes_, classes_, ...).
        return getattr(self._model, name)


def make_focal_objective(
    gamma: float,
    alpha: NDArray[Any],
) -> Callable[[NDArray[Any], NDArray[Any]], tuple[NDArray[Any], NDArray[Any]]]:
    """Build a LightGBM/XGBoost-sklearn-compatible focal-loss objective.

    Returns a callable ``obj(y_true, y_pred) -> (grad, hess)``. Shape
    handling dispatches on ``len(alpha)``:

    - **Binary** (``len(alpha) == 2``): ``y_pred`` is a 1D raw-logit
      vector of length ``n_samples``; grad/hess are returned 1D.
      Before this branch existed, binary calls crashed with
      ``IndexError: index 1 is out of bounds for axis 1 with size 1``
      because the multiclass path indexed a 2D proba matrix with no
      second axis.
    - **Multiclass** (``len(alpha) >= 3``): ``y_pred`` is the
      ``(n_samples, n_classes)`` raw-score matrix (or the class-major
      1D flattening LightGBM sometimes passes); grad/hess match shape.

    Both LightGBM (>=4.0) and XGBoost (>=2.0) sklearn wrappers call
    custom objectives with these conventions.
    """
    is_binary = len(alpha) == 2

    def objective(
        y_true: NDArray[Any],
        y_pred: NDArray[Any],
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        y = y_true.astype(int)
        if is_binary:
            # Binary path: y_pred is 1D logits. Return 1D grad/hess.
            z_1d = np.asarray(y_pred).ravel()
            return _binary_focal_grad_hess(z_1d, y, gamma, alpha)
        # LightGBM passes `y_pred` as (n_samples * n_classes,) in class-major
        # order when n_classes > 2; the sklearn wrapper may or may not
        # pre-reshape. Handle both so this callable works for both libs.
        if y_pred.ndim == 1:
            n_samples = len(y)
            n_classes = y_pred.size // n_samples
            z_2d = y_pred.reshape(n_classes, n_samples).T
            p = _softmax(z_2d)
            grad, hess = _focal_grad_hess(p, y, gamma, alpha)
            return grad.T.ravel(), hess.T.ravel()
        p = _softmax(y_pred)
        return _focal_grad_hess(p, y, gamma, alpha)

    return objective
