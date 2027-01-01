"""Explain individual declines from both models and write the results.

Run from the repo root:
    PYTHONPATH=src python scripts/explain_declines.py

Trains both models on the same seed/split as every earlier script,
explains the first three test transactions the logistic model declines
at threshold 0.5 with both models, and computes global mean
|contribution| rankings over the whole test set. Writes
results/explanations.json. All numbers are reproducible from the
committed code and seed.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.data import generate
from payment_approval.explain import (
    explain_gbm,
    explain_logistic,
    mean_abs_contributions,
    top_drivers,
)
from payment_approval.gbm import GradientBoostedApprovalModel
from payment_approval.model import LogisticApprovalModel, train_test_split


def _round_expl(expl: dict) -> dict:
    return {
        "model": expl["model"],
        "base_value": round(expl["base_value"], 4),
        "score_log_odds": round(expl["score_log_odds"], 4),
        "probability": round(expl["probability"], 4),
        "contributions": [
            {
                "feature": c["feature"],
                "contribution": round(c["contribution"], 4),
                "value": round(c["value"], 4),
            }
            for c in expl["contributions"]
        ],
        "top_decline_drivers": [
            {"feature": c["feature"], "contribution": round(c["contribution"], 4)}
            for c in top_drivers(expl, k=3, toward="decline")
        ],
    }


def main() -> None:
    ds = generate(n=5000, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)
    names = ds.feature_names

    logistic = LogisticApprovalModel().fit(X_tr, y_tr)
    gbm = GradientBoostedApprovalModel().fit(X_tr, y_tr)

    proba = logistic.predict_proba(X_te)
    declined_idx = [i for i in range(len(y_te)) if proba[i] < 0.5][:3]

    examples = []
    for i in declined_idx:
        examples.append(
            {
                "test_index": int(i),
                "true_label": int(y_te[i]),
                "features": {name: round(float(X_te[i, j]), 4) for j, name in enumerate(names)},
                "logistic": _round_expl(explain_logistic(logistic, X_te[i], names)),
                "gbm": _round_expl(explain_gbm(gbm, X_te[i], names)),
            }
        )

    logistic_expls = [explain_logistic(logistic, X_te[i], names) for i in range(len(y_te))]
    gbm_expls = [explain_gbm(gbm, X_te[i], names) for i in range(len(y_te))]

    results = {
        "dataset": {"n": int(len(ds.y)), "seed": 42},
        "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "seed": 7},
        "method": (
            "Exact additive decomposition in log-odds space: logistic contributions are "
            "coef_j * (x_j - mean_j) / std_j with the intercept as base value; GBM stump "
            "outputs are attributed to each stump's split feature with the initial "
            "log-odds as base value. base + sum(contributions) == score for every row."
        ),
        "declined_examples_threshold_0.5_logistic": examples,
        "global_mean_abs_contributions": {
            "logistic": [
                {**r, "mean_abs_contribution": round(r["mean_abs_contribution"], 4)}
                for r in mean_abs_contributions(logistic_expls, names)
            ],
            "gbm": [
                {**r, "mean_abs_contribution": round(r["mean_abs_contribution"], 4)}
                for r in mean_abs_contributions(gbm_expls, names)
            ],
        },
    }
    out = Path(__file__).resolve().parent.parent / "results" / "explanations.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
