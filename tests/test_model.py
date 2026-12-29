import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from payment_approval.data import generate
from payment_approval.model import (
    LogisticApprovalModel,
    auc_score,
    threshold_metrics,
    train_test_split,
)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = generate(n=1500, seed=42)
        cls.X_tr, cls.X_te, cls.y_tr, cls.y_te = train_test_split(ds.X, ds.y)
        cls.model = LogisticApprovalModel().fit(cls.X_tr, cls.y_tr)
        cls.proba = cls.model.predict_proba(cls.X_te)

    def test_proba_in_unit_interval(self):
        self.assertTrue(np.all((self.proba >= 0) & (self.proba <= 1)))

    def test_auc_beats_chance(self):
        self.assertGreater(auc_score(self.y_te, self.proba), 0.65)

    def test_auc_perfect_and_random(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_amount_ratio_coefficient_negative(self):
        # Feature index 1 is amount_ratio: spending far above typical should
        # lower approval probability under the documented label rule.
        self.assertLess(self.model.coef_[1], 0)

    def test_threshold_metrics_keys(self):
        m = threshold_metrics(self.y_te, self.proba, 0.5)
        for key in ("approval_rate_predicted", "decline_precision", "decline_recall", "accuracy"):
            self.assertIn(key, m)
            self.assertGreaterEqual(m[key], 0.0)
            self.assertLessEqual(m[key], 1.0)


if __name__ == "__main__":
    unittest.main()
