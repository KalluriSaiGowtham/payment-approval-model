import sys
import unittest
from pathlib import Path

import numpy as np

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


class TestExplain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = generate(n=1000, seed=42)
        cls.names = ds.feature_names
        X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)
        cls.X_te = X_te
        cls.logistic = LogisticApprovalModel().fit(X_tr, y_tr)
        # Small GBM so the test suite stays fast.
        cls.gbm = GradientBoostedApprovalModel(n_estimators=50).fit(X_tr, y_tr)

    def test_logistic_contributions_sum_to_score(self):
        for i in range(5):
            expl = explain_logistic(self.logistic, self.X_te[i], self.names)
            total = expl["base_value"] + sum(c["contribution"] for c in expl["contributions"])
            self.assertAlmostEqual(total, expl["score_log_odds"], places=9)
            proba = float(self.logistic.predict_proba(self.X_te[i : i + 1])[0])
            self.assertAlmostEqual(expl["probability"], proba, places=9)

    def test_gbm_contributions_sum_to_score(self):
        for i in range(5):
            expl = explain_gbm(self.gbm, self.X_te[i], self.names)
            total = expl["base_value"] + sum(c["contribution"] for c in expl["contributions"])
            self.assertAlmostEqual(total, expl["score_log_odds"], places=9)
            proba = float(self.gbm.predict_proba(self.X_te[i : i + 1])[0])
            self.assertAlmostEqual(expl["probability"], proba, places=9)

    def test_average_transaction_has_zero_logistic_contributions(self):
        expl = explain_logistic(self.logistic, self.logistic.mean_, self.names)
        for c in expl["contributions"]:
            self.assertAlmostEqual(c["contribution"], 0.0, places=9)

    def test_high_amount_ratio_pushes_toward_decline(self):
        x = self.logistic.mean_.copy()
        j = self.names.index("amount_ratio")
        x[j] = self.logistic.mean_[j] + 5 * self.logistic.std_[j]
        expl = explain_logistic(self.logistic, x, self.names)
        entry = next(c for c in expl["contributions"] if c["feature"] == "amount_ratio")
        self.assertLess(entry["contribution"], 0.0)

    def test_top_drivers_are_negative_and_ranked(self):
        expl = explain_logistic(self.logistic, self.X_te[0], self.names)
        drivers = top_drivers(expl, k=3, toward="decline")
        for d in drivers:
            self.assertLess(d["contribution"], 0.0)
        mags = [abs(d["contribution"]) for d in drivers]
        self.assertEqual(mags, sorted(mags, reverse=True))

    def test_global_ranking_covers_all_features_sorted(self):
        expls = [explain_gbm(self.gbm, self.X_te[i], self.names) for i in range(20)]
        ranking = mean_abs_contributions(expls, self.names)
        self.assertEqual({r["feature"] for r in ranking}, set(self.names))
        vals = [r["mean_abs_contribution"] for r in ranking]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertTrue(all(v >= 0 for v in vals))


if __name__ == "__main__":
    unittest.main()
