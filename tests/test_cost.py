import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from payment_approval.cost import best_threshold, evaluate_threshold, threshold_sweep
from payment_approval.data import generate
from payment_approval.model import LogisticApprovalModel, train_test_split


class TestCostMath(unittest.TestCase):
    def test_hand_computed_net_value(self):
        # Approve rows with proba >= 0.5: row 0 (good, $100) and row 1
        # (bad, $200). Net = 100*0.015 - 200*0.25 = 1.5 - 50 = -48.5.
        y = np.array([1, 0, 1, 0])
        proba = np.array([0.9, 0.8, 0.2, 0.1])
        amounts = np.array([100.0, 200.0, 50.0, 40.0])
        row = evaluate_threshold(y, proba, amounts, 0.5, expected_loss_rate=0.25)
        self.assertAlmostEqual(row["interchange_revenue"], 1.5)
        self.assertAlmostEqual(row["expected_loss"], 50.0)
        self.assertAlmostEqual(row["net_value"], -48.5)
        self.assertEqual(row["n_good_approved"], 1)
        self.assertEqual(row["n_bad_approved"], 1)
        self.assertAlmostEqual(row["net_value_per_1000"], -48.5 / 4 * 1000)

    def test_decline_everything_is_zero(self):
        y = np.array([1, 0])
        proba = np.array([0.9, 0.9])
        amounts = np.array([100.0, 100.0])
        row = evaluate_threshold(y, proba, amounts, 1.01)
        self.assertEqual(row["net_value"], 0.0)
        self.assertEqual(row["n_approved"], 0)

    def test_higher_loss_rate_never_raises_net(self):
        y = np.array([1, 0, 1, 0])
        proba = np.array([0.9, 0.8, 0.7, 0.2])
        amounts = np.array([100.0, 200.0, 50.0, 40.0])
        low = evaluate_threshold(y, proba, amounts, 0.5, expected_loss_rate=0.1)
        high = evaluate_threshold(y, proba, amounts, 0.5, expected_loss_rate=0.5)
        self.assertLess(high["net_value"], low["net_value"])


class TestSweepOnTrainedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = generate(n=1500, seed=42)
        X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y)
        model = LogisticApprovalModel().fit(X_tr, y_tr)
        cls.y_te, cls.amounts = y_te, X_te[:, 0]
        cls.sweep = threshold_sweep(y_te, model.predict_proba(X_te), cls.amounts)

    def test_sweep_shape_and_ranges(self):
        self.assertEqual(len(self.sweep), 19)
        for row in self.sweep:
            self.assertTrue(0.0 <= row["approval_rate_predicted"] <= 1.0)
            self.assertTrue(0.0 <= row["decline_precision"] <= 1.0)

    def test_approval_rate_falls_as_threshold_rises(self):
        rates = [r["approval_rate_predicted"] for r in self.sweep]
        self.assertTrue(all(a >= b for a, b in zip(rates, rates[1:])))

    def test_best_threshold_is_sweep_maximum(self):
        best = best_threshold(self.sweep)
        self.assertEqual(best["net_value"], max(r["net_value"] for r in self.sweep))
        self.assertGreaterEqual(best["net_value"], 0.0)


if __name__ == "__main__":
    unittest.main()
