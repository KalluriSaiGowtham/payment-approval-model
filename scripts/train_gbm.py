"""Train the gradient-boosted model and compare it with the baseline.

Run from the repo root:
    PYTHONPATH=src python scripts/train_gbm.py

Uses the exact same dataset seed and train/test split as
``scripts/train_baseline.py`` so the comparison is apples-to-apples.
Writes results/gbm_results.json, including the logistic baseline's test
AUC recomputed on the same split.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.data import approval_rate, generate
from payment_approval.gbm import GradientBoostedApprovalModel
from payment_approval.model import (
    LogisticApprovalModel,
    auc_score,
    threshold_metrics,
    train_test_split,
)


def _rounded(metrics_list):
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
        for m in metrics_list
    ]


def main() -> None:
    ds = generate(n=5000, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)

    baseline = LogisticApprovalModel().fit(X_tr, y_tr)
    baseline_auc = auc_score(y_te, baseline.predict_proba(X_te))

    gbm = GradientBoostedApprovalModel().fit(X_tr, y_tr)
    proba = gbm.predict_proba(X_te)
    gbm_auc = auc_score(y_te, proba)

    results = {
        "dataset": {"n": int(len(ds.y)), "seed": 42, "approval_rate": round(approval_rate(ds.y), 4)},
        "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "seed": 7},
        "model": "gradient boosting (numpy, boosted stumps, Newton leaf steps, log-loss)",
        "hyperparameters": {
            "n_estimators": gbm.n_estimators,
            "learning_rate": gbm.learning_rate,
            "max_depth": gbm.max_depth,
            "min_leaf": gbm.min_leaf,
        },
        "test_auc": round(gbm_auc, 4),
        "baseline_test_auc_same_split": round(baseline_auc, 4),
        "auc_lift_vs_baseline": round(gbm_auc - baseline_auc, 4),
        "thresholds": _rounded([threshold_metrics(y_te, proba, t) for t in (0.3, 0.5, 0.7)]),
        "feature_importances": {
            name: round(float(v), 4)
            for name, v in zip(ds.feature_names, gbm.feature_importances_)
        },
    }
    out = Path(__file__).resolve().parent.parent / "results" / "gbm_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
