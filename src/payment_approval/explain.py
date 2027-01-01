"""Per-transaction feature explanations in log-odds space.

Both models in this repo are additive, so their scores decompose *exactly*
into per-feature contributions — the property SHAP values formalize
(additivity / local accuracy). No sampling or approximation is involved:

- Logistic regression: the log-odds are
  ``intercept + sum_j coef_j * (x_j - mean_j) / std_j``, so feature j's
  contribution is ``coef_j * (x_j - mean_j) / std_j`` and the base value
  is the intercept (the score of an average transaction, where every
  standardized feature is 0).
- Gradient boosting with depth-1 trees (stumps): every tree splits on
  exactly one feature, so each tree's whole output is attributed to that
  feature. The base value is the model's initial log-odds (the training
  approval rate on the logit scale); a tree that never split contributes
  to the base.

In both cases ``base_value + sum(contributions) == score`` exactly (up to
floating-point rounding), which the tests verify. Contributions are in
log-odds: a contribution of -1.0 multiplies the approval odds by e^-1
(about 0.37). Positive contributions push toward approval, negative ones
toward decline.
"""

from __future__ import annotations

import numpy as np

from .gbm import GradientBoostedApprovalModel, _tree_predict
from .model import LogisticApprovalModel


def _ranked(contributions: np.ndarray, feature_names: list[str]) -> list[dict]:
    order = np.argsort(-np.abs(contributions))
    return [
        {
            "feature": feature_names[j],
            "contribution": float(contributions[j]),
            "value": None,
        }
        for j in order
    ]


def explain_logistic(
    model: LogisticApprovalModel,
    x: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Exact additive explanation of one logistic score (log-odds)."""
    x = np.asarray(x, dtype=float)
    standardized = (x - model.mean_) / model.std_
    contributions = model.coef_ * standardized
    score = float(model.intercept_ + contributions.sum())
    ranked = _ranked(contributions, feature_names)
    for entry, j in zip(ranked, np.argsort(-np.abs(contributions))):
        entry["value"] = float(x[j])
    return {
        "model": "logistic",
        "base_value": float(model.intercept_),
        "contributions": ranked,
        "score_log_odds": score,
        "probability": float(1.0 / (1.0 + np.exp(-np.clip(score, -30, 30)))),
    }


def explain_gbm(
    model: GradientBoostedApprovalModel,
    x: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Exact additive explanation of one GBM score (log-odds).

    Each stump's output is attributed to its split feature; unsplit
    trees add to the base value.
    """
    x = np.asarray(x, dtype=float).reshape(1, -1)
    contributions = np.zeros(len(feature_names))
    base = float(model.init_log_odds_)
    for tree in model.trees_:
        out = float(model.learning_rate * _tree_predict(tree, x)[0])
        if tree.is_leaf:
            base += out
        else:
            contributions[tree.feature] += out
    score = float(base + contributions.sum())
    ranked = _ranked(contributions, feature_names)
    for entry, j in zip(ranked, np.argsort(-np.abs(contributions))):
        entry["value"] = float(x[0, j])
    return {
        "model": "gbm",
        "base_value": base,
        "contributions": ranked,
        "score_log_odds": score,
        "probability": float(1.0 / (1.0 + np.exp(-np.clip(score, -30, 30)))),
    }


def mean_abs_contributions(explanations: list[dict], feature_names: list[str]) -> list[dict]:
    """Global importance: mean |contribution| per feature over explanations."""
    totals = {name: 0.0 for name in feature_names}
    for expl in explanations:
        for entry in expl["contributions"]:
            totals[entry["feature"]] += abs(entry["contribution"])
    n = max(len(explanations), 1)
    ranked = sorted(totals.items(), key=lambda kv: -kv[1])
    return [
        {"feature": name, "mean_abs_contribution": float(total / n)}
        for name, total in ranked
    ]


def top_drivers(explanation: dict, k: int = 3, toward: str = "decline") -> list[dict]:
    """The k strongest contributions pushing toward decline (or approval)."""
    contribs = explanation["contributions"]
    if toward == "decline":
        chosen = [c for c in contribs if c["contribution"] < 0]
    else:
        chosen = [c for c in contribs if c["contribution"] > 0]
    return chosen[:k]
