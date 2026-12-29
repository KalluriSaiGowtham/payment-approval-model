"""Train the baseline approval model on synthetic data and write metrics.

Run from the repo root:
    PYTHONPATH=src python scripts/train_baseline.py

Writes results/baseline_results.json. Every number in the README comes from
this script's committed output.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.data import approval_rate, generate
from payment_approval.model import (
    LogisticApprovalModel,
    auc_score,
    threshold_metrics,
    train_test_split,
)


def main() -> None:
    ds = generate(n=5000, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)
    model = LogisticApprovalModel().fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)

    results = {
        "dataset": {"n": int(len(ds.y)), "seed": 42, "approval_rate": round(approval_rate(ds.y), 4)},
        "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "seed": 7},
        "model": "logistic regression (numpy, full-batch GD, standardized features)",
        "test_auc": round(auc_score(y_te, proba), 4),
        "thresholds": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in threshold_metrics(y_te, proba, t).items()}
            for t in (0.3, 0.5, 0.7)
        ],
        "coefficients": {
            name: round(float(w), 4)
            for name, w in zip(ds.feature_names, model.coef_)
        },
    }
    out = Path(__file__).resolve().parent.parent / "results" / "baseline_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
