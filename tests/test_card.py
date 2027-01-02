import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from payment_approval.card import (
    build_experiment_log,
    load_results,
    render_model_card,
    validate_consistency,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


class TestCard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = load_results(RESULTS_DIR)

    def test_committed_results_are_consistent(self):
        self.assertEqual(validate_consistency(self.results), [])

    def test_tampered_auc_is_caught(self):
        bad = copy.deepcopy(self.results)
        bad["gbm"]["test_auc"] = 0.99
        problems = validate_consistency(bad)
        self.assertTrue(any("lift" in p for p in problems))

    def test_mismatched_seed_is_caught(self):
        bad = copy.deepcopy(self.results)
        bad["thresholds"]["dataset"]["seed"] = 123
        problems = validate_consistency(bad)
        self.assertTrue(any("seed" in p for p in problems))

    def test_experiment_log_covers_four_experiments_in_day_order(self):
        log = build_experiment_log(self.results)
        self.assertEqual([e["day"] for e in log], [9, 10, 11, 12])
        for entry in log:
            self.assertTrue((RESULTS_DIR.parent / entry["source_file"]).exists())

    def test_card_numbers_come_from_results(self):
        card = render_model_card(self.results, build_experiment_log(self.results))
        self.assertIn(str(self.results["baseline"]["test_auc"]), card)
        self.assertIn(str(self.results["gbm"]["test_auc"]), card)
        logi = next(
            m for m in self.results["thresholds"]["models"] if m["model"] == "logistic_baseline"
        )
        self.assertIn(str(logi["best_net_value_per_1000"]), card)
        self.assertIn("synthetic", card.lower())
        self.assertIn("Not", card)  # out-of-scope / not-for-production wording

    def test_card_names_top_driver_from_explanations(self):
        card = render_model_card(self.results, build_experiment_log(self.results))
        top = self.results["explanations"]["global_mean_abs_contributions"]["logistic"][0]
        self.assertIn(top["feature"], card)
        self.assertIn(str(top["mean_abs_contribution"]), card)


if __name__ == "__main__":
    unittest.main()
