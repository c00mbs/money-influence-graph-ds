import unittest

from money_influence_graph.retrieval_eval import (RelevanceTriple,
                                                  evaluate_index,
                                                  evaluate_triples,
                                                  hard_negatives,
                                                  ranking_metrics)
from money_influence_graph.tfidf import TfidfIndex


def fixture_index():
    return TfidfIndex([
        ("f1", "solar energy lobbying disclosure"),
        ("f2", "highway transport funding"),
        ("f3", "solar jobs training grant"),
    ])


class RankingMetricsTests(unittest.TestCase):
    def test_perfect_and_second_place(self):
        perfect = ranking_metrics(["f1", "f3"], {"f1"}, ks=(1, 3))
        self.assertEqual(perfect["recall@1"], 1.0)
        self.assertEqual(perfect["mrr"], 1.0)
        second = ranking_metrics(["f3", "f1"], {"f1"}, ks=(1, 3))
        self.assertEqual(second["recall@1"], 0.0)
        self.assertEqual(second["mrr"], 0.5)
        self.assertLess(second["ndcg@3"], 1.0)

    def test_empty_relevant_rejected(self):
        with self.assertRaises(ValueError):
            ranking_metrics(["f1"], set())


class EvaluateIndexTests(unittest.TestCase):
    def test_macro_metrics_and_label(self):
        report = evaluate_index(fixture_index(), [
            {"query": "solar lobbying", "relevant_ids": ["f1"]},
            {"query": "highway funding", "relevant_ids": ["f2"]},
        ])
        self.assertEqual(report["macro"]["recall@1"], 1.0)
        self.assertEqual(report["n_queries"], 2)
        self.assertIn("fictional", report["label"])


class TripleTests(unittest.TestCase):
    def test_win_loss_tie_and_failures(self):
        report = evaluate_triples(fixture_index(), [
            RelevanceTriple("solar lobbying", "f1", "f2"),   # win
            RelevanceTriple("solar lobbying", "f2", "f1"),   # loss
            RelevanceTriple("zzzqqq", "f1", "f2"),           # tie at 0
        ])
        self.assertEqual((report["wins"], report["ties"], report["losses"]),
                         (1, 1, 1))
        self.assertAlmostEqual(report["triple_accuracy"], 0.5)
        self.assertEqual(len(report["failures"]), 2)

    def test_unknown_doc_scores_zero_not_crash(self):
        report = evaluate_triples(fixture_index(), [
            RelevanceTriple("solar lobbying", "f1", "missing-id")])
        self.assertEqual(report["wins"], 1)

    def test_triple_validation(self):
        with self.assertRaises(ValueError):
            RelevanceTriple("q", "f1", "f1")
        with self.assertRaises(ValueError):
            evaluate_triples(fixture_index(), [])

    def test_hard_negatives_mines_confusable_doc(self):
        triples = hard_negatives(fixture_index(), [
            {"query": "solar", "relevant_ids": ["f1"]}])
        self.assertEqual(len(triples), 1)
        self.assertEqual(triples[0].distractor_id, "f3")


if __name__ == "__main__":
    unittest.main()
