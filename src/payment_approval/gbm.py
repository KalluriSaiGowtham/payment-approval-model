"""Gradient-boosted approval model (numpy only).

A small gradient-boosting machine for binary approval prediction, in the
same spirit as XGBoost/LightGBM but implemented from scratch with numpy so
the repo stays dependency-light and every step is inspectable:

- The model is an additive ensemble of shallow regression trees fitted to
  the gradient of the log-loss (residuals ``y - p``).
- Each leaf's output uses the Newton step for log-loss,
  ``sum(residuals) / sum(p * (1 - p))``, which is the standard second-order
  leaf update used by XGBoost-style boosters.
- Trees are depth-limited with a minimum leaf size; splits are chosen by
  exhaustive search over per-feature quantile thresholds to maximize
  squared-error reduction on the residuals.
- The committed configuration uses depth-1 trees (boosted stumps). The
  synthetic label rule is additive in the features, and on the committed
  split stumps generalize slightly better than depth-2 trees, which chase
  interactions the data does not contain (see results/gbm_results.json
  vs. results/baseline_results.json).

Feature importances are the total split gain attributed to each feature,
normalized to sum to 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import _sigmoid


@dataclass
class _Node:
    """One regression-tree node; leaves carry ``value`` (the Newton step)."""

    value: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _leaf_value(resid: np.ndarray, proba: np.ndarray) -> float:
    denom = float(np.sum(proba * (1.0 - proba)))
    if denom <= 1e-9:
        return 0.0
    return float(np.sum(resid) / denom)


def _best_split(X: np.ndarray, resid: np.ndarray, min_leaf: int, n_thresholds: int):
    """Return (gain, feature, threshold) of the best split, or None."""
    n, d = X.shape
    base_sse = float(np.sum((resid - resid.mean()) ** 2))
    best = None
    for j in range(d):
        col = X[:, j]
        qs = np.unique(np.quantile(col, np.linspace(0.05, 0.95, n_thresholds)))
        for t in qs:
            left = col <= t
            nl = int(left.sum())
            if nl < min_leaf or n - nl < min_leaf:
                continue
            rl, rr = resid[left], resid[~left]
            sse = float(np.sum((rl - rl.mean()) ** 2) + np.sum((rr - rr.mean()) ** 2))
            gain = base_sse - sse
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, j, float(t))
    return best


def _fit_tree(
    X: np.ndarray,
    resid: np.ndarray,
    proba: np.ndarray,
    depth: int,
    max_depth: int,
    min_leaf: int,
    n_thresholds: int,
    gains: np.ndarray,
) -> _Node:
    node = _Node(value=_leaf_value(resid, proba))
    if depth >= max_depth or len(resid) < 2 * min_leaf:
        return node
    split = _best_split(X, resid, min_leaf, n_thresholds)
    if split is None:
        return node
    gain, j, t = split
    gains[j] += gain
    left_mask = X[:, j] <= t
    node.feature, node.threshold = j, t
    node.left = _fit_tree(
        X[left_mask], resid[left_mask], proba[left_mask],
        depth + 1, max_depth, min_leaf, n_thresholds, gains,
    )
    node.right = _fit_tree(
        X[~left_mask], resid[~left_mask], proba[~left_mask],
        depth + 1, max_depth, min_leaf, n_thresholds, gains,
    )
    return node


def _tree_predict(node: _Node, X: np.ndarray) -> np.ndarray:
    out = np.full(len(X), node.value)
    if node.is_leaf:
        return out
    left_mask = X[:, node.feature] <= node.threshold
    if left_mask.any():
        out[left_mask] = _tree_predict(node.left, X[left_mask])
    if (~left_mask).any():
        out[~left_mask] = _tree_predict(node.right, X[~left_mask])
    return out


@dataclass
class GradientBoostedApprovalModel:
    """Additive ensemble of shallow trees on log-loss (numpy GBM)."""

    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 1
    min_leaf: int = 20
    n_thresholds: int = 32

    trees_: list[_Node] = field(default_factory=list, init=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedApprovalModel":
        base_rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.init_log_odds_ = float(np.log(base_rate / (1.0 - base_rate)))
        scores = np.full(len(y), self.init_log_odds_)
        gains = np.zeros(X.shape[1])
        self.trees_ = []
        for _ in range(self.n_estimators):
            proba = _sigmoid(scores)
            resid = y - proba
            tree = _fit_tree(
                X, resid, proba, 0, self.max_depth, self.min_leaf,
                self.n_thresholds, gains,
            )
            scores = scores + self.learning_rate * _tree_predict(tree, X)
            self.trees_.append(tree)
        total = gains.sum()
        self.feature_importances_ = gains / total if total > 0 else gains
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        scores = np.full(len(X), self.init_log_odds_)
        for tree in self.trees_:
            scores = scores + self.learning_rate * _tree_predict(tree, X)
        return scores

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.decision_function(X))
