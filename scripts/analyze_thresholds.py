"""Cost-based threshold analysis for both approval models.

Run from the repo root:
    PYTHONPATH=src python scripts/analyze_thresholds.py

Trains the logistic baseline and the GBM on the same seed/split as the
earlier scripts, sweeps the approval threshold from 0.05 to 0.95, and
writes results/threshold_results.json with the net-value curve and the
value-maximizing threshold for each model under the documented cost
assumptions in payment_approval.cost.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.cost import AMOUNT_COLUMN, best_threshold, threshold_sweep
from payment_approval.data import approval_rate, generate
from payment_approval.gbm import GradientBoostedApprovalModel
from payment_approval.model import LogisticApprovalModel, train_test_split

INTERCHANGE_RATE = 0.015
EXPECTED_LOSS_RATE = 0.05
SENSITIVITY_LOSS_RATES = (0.02, 0.05, 0.10, 0.25)


def _rounded(rows):
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        for row in rows
    ]


def _analyze(name, model, X_tr, y_tr, X_te, y_te):
    proba = model.predict_proba(X_te)
    amounts = X_te[:, AMOUNT_COLUMN]
    sweep = threshold_sweep(
        y_te, proba, amounts,
        interchange_rate=INTERCHANGE_RATE,
        expected_loss_rate=EXPECTED_LOSS_RATE,
    )
    best = best_threshold(sweep)
    at_default = next(r for r in sweep if r["threshold"] == 0.5)
    sensitivity = []
    for rate in SENSITIVITY_LOSS_RATES:
        s = threshold_sweep(y_te, proba, amounts, interchange_rate=INTERCHANGE_RATE,
                             expected_loss_rate=rate)
        b = best_threshold(s)
        sensitivity.append({
            "expected_loss_rate": rate,
            "best_threshold": round(b["threshold"], 4),
            "best_net_value_per_1000": round(b["net_value_per_1000"], 4),
            "best_approval_rate_predicted": round(b["approval_rate_predicted"], 4),
        })
    return {
        "model": name,
        "best_threshold": round(best["threshold"], 4),
        "best_net_value_per_1000": round(best["net_value_per_1000"], 4),
        "net_value_per_1000_at_0_5": round(at_default["net_value_per_1000"], 4),
        "gain_vs_default_per_1000": round(
            best["net_value_per_1000"] - at_default["net_value_per_1000"], 4
        ),
        "sensitivity_to_loss_rate": sensitivity,
        "sweep": _rounded(sweep),
    }


def main() -> None:
    ds = generate(n=5000, seed=42)
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)
    results = {
        "dataset": {"n": int(len(ds.y)), "seed": 42, "approval_rate": round(approval_rate(ds.y), 4)},
        "split": {"train": int(len(y_tr)), "test": int(len(y_te)), "seed": 7},
        "assumptions": {
            "interchange_rate": INTERCHANGE_RATE,
            "expected_loss_rate_on_bad_approval": EXPECTED_LOSS_RATE,
            "note": "Illustrative parameters documented in src/payment_approval/cost.py, not measured values.",
        },
        "models": [
            _analyze("logistic_baseline", LogisticApprovalModel().fit(X_tr, y_tr), X_tr, y_tr, X_te, y_te),
            _analyze("gradient_boosting", GradientBoostedApprovalModel().fit(X_tr, y_tr), X_tr, y_tr, X_te, y_te),
        ],
    }
    out = Path(__file__).resolve().parent.parent / "results" / "threshold_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "models"}, indent=2))
    for m in results["models"]:
        print(m["model"], "best_threshold", m["best_threshold"],
              "net/1000", m["best_net_value_per_1000"],
              "vs @0.5", m["net_value_per_1000_at_0_5"])


if __name__ == "__main__":
    main()
