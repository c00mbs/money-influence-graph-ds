"""Labelled evaluation floors: measured numbers must stay honest."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.evaluate import evaluate_all


class TestEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_all()

    def test_fictional_and_disclaimed(self):
        self.assertTrue(self.report["fictional_data"])
        self.assertIn("not corruption", self.report["disclaimer"])

    def test_metric_floors(self):
        r = self.report
        self.assertGreaterEqual(r["entity_resolution"]["f1"], 0.9)
        self.assertGreaterEqual(r["topic_clustering"]["purity"], 0.9)
        self.assertGreaterEqual(r["retrieval"]["precision_at_5"], 0.8)
        self.assertGreaterEqual(r["agent"]["intent_accuracy"], 0.9)
        self.assertEqual(r["agent"]["refusal_accuracy"], 1.0)
        self.assertEqual(r["agent"]["citation_rate_on_answerable"], 1.0)
        self.assertEqual(r["anomaly_detection"]["recall"], 1.0)
        self.assertLess(r["anomaly_detection"]["false_flag_rate"], 0.1)

    def test_evaluation_is_deterministic(self):
        self.assertEqual(evaluate_all(), self.report)


if __name__ == "__main__":
    unittest.main()
