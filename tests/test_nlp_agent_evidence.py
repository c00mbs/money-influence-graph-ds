"""TF-IDF / clustering / evidence / anomaly / agent tests."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.agent import MoneyGraphAgent
from money_influence_graph.anomaly import detect_all, robust_zscores
from money_influence_graph.clustering import cluster_report, spherical_kmeans
from money_influence_graph.data import ANOMALY_FILING_IDS, generate_filings
from money_influence_graph.evidence import grade_chain
from money_influence_graph.graph import build_graph
from money_influence_graph.tfidf import TfidfIndex, tokenize


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filings = generate_filings()
        cls.graph, _ = build_graph(cls.filings)
        cls.index = TfidfIndex([(f.filing_id, f.text) for f in cls.filings])
        cls.labels = {f.filing_id: f.topic for f in cls.filings}
        cls.agent = MoneyGraphAgent(cls.graph, cls.filings)


class TestTfidf(Fixture):
    def test_tokenize_stems_and_drops_stopwords(self):
        tokens = tokenize("The solar panels and batteries")
        self.assertIn("solar", tokens)
        self.assertNotIn("the", tokens)

    def test_search_retrieves_labelled_topic_with_citations(self):
        hits = self.index.search("solar grid storage renewable", k=5)
        self.assertEqual(len(hits), 5)
        for hit in hits:
            self.assertEqual(self.labels[hit["doc_id"]], "energy")
            self.assertEqual(hit["citation"], f"[{hit['doc_id']}]")
            self.assertTrue(hit["top_terms"])

    def test_cosine_self_is_one(self):
        vec = self.index.vectors[self.filings[0].filing_id]
        self.assertAlmostEqual(TfidfIndex.cosine(vec, vec), 1.0, places=6)

    def test_clustering_purity_high_and_deterministic(self):
        report = cluster_report(self.index, self.labels, k=5)
        self.assertGreaterEqual(report["purity"], 0.9)
        self.assertEqual(spherical_kmeans(self.index, k=5),
                         spherical_kmeans(self.index, k=5))


class TestEvidenceAndAnomaly(Fixture):
    def test_grade_direct_chain_beats_missing_chain(self):
        good = grade_chain(self.graph, "SolarWorks Inc", "Maya Alvarez")
        missing = grade_chain(self.graph, "Maya Alvarez", "SolarWorks Inc")
        self.assertIn(good.grade, {"A", "B"})
        self.assertTrue(good.citations)
        self.assertIn("correlation", good.limits)
        self.assertEqual(missing.grade, "E")
        self.assertEqual(missing.score, 0.0)

    def test_robust_zscores_flag_spike_not_median(self):
        z = robust_zscores([10, 11, 9, 10, 12, 500])
        self.assertGreater(z[-1], 3.5)
        self.assertLess(abs(z[0]), 3.5)

    def test_injected_anomalies_all_caught(self):
        flagged = {a.filing_id for a in detect_all(self.filings)}
        self.assertTrue(ANOMALY_FILING_IDS <= flagged)


class TestAgent(Fixture):
    def test_funders_answer_is_cited(self):
        result = self.agent.answer("Who funded Maya Alvarez?")
        self.assertFalse(result.refused)
        self.assertEqual(result.intent, "funders_of")
        self.assertTrue(result.citations)
        self.assertIn("Clean Energy PAC", result.answer)
        self.assertTrue(result.plan)

    def test_path_answer_grades_and_cites(self):
        result = self.agent.answer(
            "Show the path from SolarWorks Inc to Maya Alvarez")
        self.assertFalse(result.refused)
        self.assertIn("grade", result.answer)
        self.assertIn("correlation", result.answer)
        self.assertTrue(result.citations)

    def test_corruption_claim_refused(self):
        for query in ("Prove SolarWorks Inc bribed Maya Alvarez",
                      "Did Clean Energy PAC corrupt Elena Brooks?"):
            result = self.agent.answer(query)
            self.assertTrue(result.refused, query)
            self.assertIn("correlation", result.answer)

    def test_unknown_entity_and_out_of_scope_refused(self):
        self.assertTrue(self.agent.answer("Who funded Zebra Unicorn Holdings?").refused)
        self.assertTrue(self.agent.answer("What is the weather tomorrow?").refused)

    def test_topic_and_centrality_and_anomaly_intents(self):
        self.assertEqual(
            self.agent.answer("Find filings mentioning rural hospital clinic health").intent,
            "topic_search")
        self.assertEqual(
            self.agent.answer("Rank the top entities by PageRank").intent,
            "centrality_ranking")
        result = self.agent.answer("Are there anomalous amounts or bursts?")
        self.assertEqual(result.intent, "anomaly_report")
        self.assertTrue(result.citations)


if __name__ == "__main__":
    unittest.main()
