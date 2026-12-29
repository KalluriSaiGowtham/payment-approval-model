import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from payment_approval.data import FEATURE_NAMES, approval_rate, generate


class TestDataGenerator(unittest.TestCase):
    def test_shape_and_features(self):
        ds = generate(n=200, seed=1)
        self.assertEqual(ds.X.shape, (200, len(FEATURE_NAMES)))
        self.assertEqual(ds.y.shape, (200,))
        self.assertTrue(set(np.unique(ds.y)) <= {0, 1})

    def test_reproducible_with_seed(self):
        a = generate(n=100, seed=3)
        b = generate(n=100, seed=3)
        self.assertTrue(np.array_equal(a.X, b.X))
        self.assertTrue(np.array_equal(a.y, b.y))

    def test_different_seed_differs(self):
        a = generate(n=100, seed=3)
        b = generate(n=100, seed=4)
        self.assertFalse(np.array_equal(a.y, b.y))

    def test_approval_rate_in_range(self):
        ds = generate(n=2000, seed=42)
        rate = approval_rate(ds.y)
        self.assertGreater(rate, 0.5)
        self.assertLess(rate, 0.98)


if __name__ == "__main__":
    unittest.main()
