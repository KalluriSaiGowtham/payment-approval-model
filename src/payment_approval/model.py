"""Baseline card-authorization approval model.

Logistic regression trained by full-batch gradient descent on standardized
features (numpy only, no scikit-learn dependency), with ranking and
threshold metrics an issuer cares about: AUC, and approval rate / fraud-risk
trade-off captured by precision and recall on the *decline* class at a chosen
probability threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class LogisticApprovalModel:
    lr: float = 0.1
    epochs: int = 300
    l2: float = 1e-3

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticApprovalModel":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        w = np.zeros(d)
        b = 0.0
        for _ in range(self.epochs):
            p = _sigmoid(Xs @ w + b)
            err = p - y
            grad_w = Xs.T @ err / n + self.l2 * w
            grad_b = err.mean()
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.coef_ = w
        self.intercept_ = float(b)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        return _sigmoid(Xs @ self.coef_ + self.intercept_)


def train_test_split(X, y, test_frac=0.25, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(len(y) * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], X[te], y[tr], y[te]


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), ties handled by average ranks."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    pos = y_true == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def threshold_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Metrics at a threshold, framed for authorization decisions.

    A prediction >= threshold means "approve". ``decline_precision`` is the
    share of declined attempts that truly would not approve (label 0);
    ``decline_recall`` is the share of true declines that were caught.
    """
    approve = proba >= threshold
    tp = int(((~approve) & (y_true == 0)).sum())  # correctly declined
    fp = int(((~approve) & (y_true == 1)).sum())  # wrongly declined
    fn = int(((approve) & (y_true == 0)).sum())  # wrongly approved
    return {
        "threshold": threshold,
        "approval_rate_predicted": float(approve.mean()),
        "decline_precision": tp / (tp + fp) if tp + fp else 0.0,
        "decline_recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": float((approve == (y_true == 1)).mean()),
    }
