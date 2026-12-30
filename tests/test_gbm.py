import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from payment_approval.data import generate
from payment_approval.gbm import GradientBoostedApprovalModel
from payment_approval.model import LogisticApprovalModel, auc_score, train_test_split


class TestGBM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = generate(n=1500, seed=42)
        cls.X_tr, cls.X_te, cls.y_tr, cls.y_te = train_test_split(ds.X, ds.y)
        cls.model = GradientBoostedApprovalModel(n_estimators=200, learning_rate=0.1).fit(cls.X_tr, cls.y_tr)
        cls.proba = cls.model.predict_proba(cls.X_te)

    def test_proba_in_unit_interval(self):
        self.assertTrue(np.all((self.proba >= 0) & (self.proba <= 1)))

    def test_auc_beats_chance(self):
        self.assertGreater(auc_score(self.y_te, self.proba), 0.65)

    def test_auc_at_least_logistic_baseline(self):
        baseline = LogisticApprovalModel().fit(self.X_tr, self.y_tr)
        baseline_auc = auc_score(self.y_te, baseline.predict_proba(self.X_te))
        self.assertGreaterEqual(auc_score(self.y_te, self.proba), baseline_auc - 0.01)

    def test_feature_importances_normalized(self):
        imp = self.model.feature_importances_
        self.assertEqual(len(imp), self.X_tr.shape[1])
        self.assertTrue(np.all(imp >= 0))
        self.assertAlmostEqual(float(imp.sum()), 1.0, places=6)

    def test_amount_ratio_is_top_importance(self):
        # amount_ratio (index 1) drives the documented label rule hardest,
        # so a working booster should rank it first or second.
        order = np.argsort(self.model.feature_importances_)[::-1]
        self.assertIn(1, order[:2])

    def test_fit_is_reproducible(self):
        again = GradientBoostedApprovalModel(n_estimators=200, learning_rate=0.1).fit(self.X_tr, self.y_tr)
        np.testing.assert_allclose(again.predict_proba(self.X_te), self.proba)


if __name__ == "__main__":
    unittest.main()
