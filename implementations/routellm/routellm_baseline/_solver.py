"""Pure-NumPy solvers shared by the learned routers (no torch/sklearn).

RouteLLM uses torch for the MF and BERT classifiers and sklearn
``LogisticRegression`` for the similarity-weighted Elo step. This module supplies
the same numerics in plain NumPy so the baseline stays offline and
torch/sklearn-free:

* :func:`logistic_irls` — L2-regularised binary logistic regression solved with
  IRLS/Newton, the numerical mirror of sklearn's ``LogisticRegression`` that
  ``join/compute_elo_mle_with_tie`` relies on.
* :func:`multiclass_irls` — L2-regularised multinomial logistic regression
  (softmax) for the BERT three-way head (strong / weak / tie).
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def logistic_irls(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1e-6,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> np.ndarray:
    """Fit ``P(y=1) = sigmoid(x @ w)`` with ``0.5 * l2 * ||w||^2`` regularisation.

    Args:
        x: Design matrix ``[n, p]``.
        y: Binary targets in ``{0, 1}``.
        sample_weight: Optional per-sample weight vector.
        l2: Regularisation strength (default small, for well-conditioned IRLS).

    Returns:
        The weight vector ``w`` of length ``p``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if sample_weight is None:
        sw = np.ones(len(y), dtype=np.float64)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64)

    n, p = x.shape
    w = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        mu = _sigmoid(x @ w)
        # IRLS weight: p_i (1 - p_i), floored for stability.
        s = np.clip(mu * (1.0 - mu), 1e-10, None) * sw
        z = (x @ w) + (y - mu) / np.clip(mu * (1.0 - mu), 1e-10, None)
        # Normal equations: (X' S X + l2 I) w = X' S z
        xs = x * s[:, None]
        lhs = x.T @ xs + l2 * np.eye(p)
        rhs = x.T @ (s * z)
        delta = np.linalg.solve(lhs, rhs) - w
        w = w + delta
        if float(np.max(np.abs(delta))) < tol:
            break
    return w


def multiclass_irls(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-4,
    max_iter: int = 300,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit multinomial logistic regression ``P(class c) = softmax(x @ W)[c]``.

    Returns the weight matrix ``W`` of shape ``[p, k]`` (a column per class).
    Solved with L-BFGS on the L2-regularised softmax cross-entropy, so it scales
    to the full embedding width without forming a dense Hessian.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, p = x.shape
    k = int(y.max()) + 1
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0

    def loss_and_grad(wflat: np.ndarray) -> tuple[float, np.ndarray]:
        wm = wflat.reshape(p, k)
        logits = x @ wm
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        soft = exp / exp.sum(axis=1, keepdims=True)
        ll = float(-np.sum(one_hot * np.log(np.clip(soft, 1e-12, None))) / n)
        reg = 0.5 * l2 * float(np.sum(wm * wm))
        grad = (x.T @ (soft - one_hot)) / n + l2 * wm
        return ll + reg, grad.ravel()

    w = np.zeros(p * k, dtype=np.float64)
    _, g = loss_and_grad(w)

    m = 10
    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rho_list: list[float] = []

    for _ in range(max_iter):
        q = g.copy()
        alpha: list[float] = []
        for i in range(len(s_list) - 1, -1, -1):
            a = rho_list[i] * float(s_list[i] @ q)
            alpha.append(a)
            q = q - a * y_list[i]
        r = q
        if y_list:
            gamma = float(s_list[-1] @ y_list[-1]) / float(y_list[-1] @ y_list[-1])
        else:
            gamma = 1.0
        r = gamma * r
        for i in range(len(s_list)):
            b = rho_list[i] * float(y_list[i] @ r)
            r = r + s_list[i] * (alpha[len(s_list) - 1 - i] - b)
        d = -r

        if -float(g @ d) < 1e-16:  # no descent direction left
            break

        # Backtracking line search with the Armijo sufficient-decrease condition.
        c1 = 1e-4
        step = 1.0
        f, _ = loss_and_grad(w)
        while True:
            w_new = w + step * d
            f_new, g_new = loss_and_grad(w_new)
            if f_new <= f + c1 * step * float(g @ d) or step < 1e-12:
                break
            step *= 0.5

        s = w_new - w
        yy = g_new - g
        sy = float(s @ yy)
        if sy > 1e-12:
            s_list.append(s.copy())
            y_list.append(yy.copy())
            rho_list.append(1.0 / sy)
            if len(s_list) > m:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)

        w = w_new
        g = g_new
        if float(np.max(np.abs(g))) < tol:
            break

    return w.reshape(p, k)
