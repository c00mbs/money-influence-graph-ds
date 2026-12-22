"""Entity resolution + graph construction tests (real modules)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.data import LABELLED_ENTITY_PAIRS, generate_filings
from money_influence_graph.entities import (
    levenshtein, normalize_name, pair_similarity, resolve_entities)
from money_influence_graph.graph import build_graph


class TestEntities(unittest.TestCase):
    def test_normalize_inversion_and_suffix(self):
        self.assertEqual(normalize_name("ALVAREZ, Maya"), "maya alvarez")
        self.assertEqual(normalize_name("SolarWorks, Inc."), "solar works")
        self.assertEqual(normalize_name("Clean Energy P.A.C."), "clean energy pac")

    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("same", "same"), 0)

    def test_labelled_pairs_all_correct(self):
        for a, b, should_merge in LABELLED_ENTITY_PAIRS:
            with self.subTest(a=a, b=b):
                self.assertEqual(pair_similarity(a, b).merge, should_merge)

    def test_distinguishing_token_guard(self):
        decision = pair_similarity("SolarWorks Inc", "SolarWorks Foundation")
        self.assertFalse(decision.merge)
        self.assertIn("distinguishing", decision.reason)

    def test_resolution_clusters_fictional_corpus(self):
        filings = generate_filings()
        raw = [n for f in filings for n in (f.donor_raw, f.recipient_raw)]
        result = resolve_entities(raw)
        self.assertEqual(len(result.clusters), 22)
        self.assertEqual(result.canonical("ALVAREZ, Maya"), "Maya Alvarez")
        self.assertEqual(result.canonical("Solar Works Inc"), "SolarWorks Inc")
        # Distinct legal entities stay distinct.
        self.assertNotEqual(result.canonical("SolarWorks Inc"),
                            result.canonical("SolarWorks Foundation"))


class TestGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filings = generate_filings()
        cls.graph, _ = build_graph(cls.filings)

    def test_deterministic_generation(self):
        again = generate_filings()
        self.assertEqual([f.to_dict() for f in self.filings],
                         [f.to_dict() for f in again])

    def test_graph_shape_and_provenance(self):
        summary = self.graph.summary()
        self.assertEqual(summary["filings"], 108)
        self.assertEqual(summary["nodes"], 27)  # 22 entities + 5 bills
        for edge in self.graph.edges.values():
            self.assertTrue(edge.filing_ids)
            for fid in edge.filing_ids:
                self.assertIn(fid, self.graph.filings)

    def test_funders_sorted_with_citations(self):
        funders = self.graph.funders_of("Maya Alvarez")
        amounts = [e.total_amount for e in funders if e.total_amount > 0]
        self.assertEqual(amounts, sorted(amounts, reverse=True))
        self.assertEqual(funders[0].source, "Clean Energy PAC")

    def test_shortest_and_strongest_path(self):
        path = self.graph.shortest_path("SolarWorks Inc", "Maya Alvarez")
        self.assertIsNotNone(path)
        self.assertEqual(path[0], "SolarWorks Inc")
        self.assertEqual(path[-1], "Maya Alvarez")
        strongest = self.graph.strongest_path("SolarWorks Inc", "Maya Alvarez")
        self.assertIsNotNone(strongest)
        self.assertGreater(strongest[1], 0)
        self.assertIsNone(self.graph.shortest_path("Maya Alvarez", "SolarWorks Inc"))

    def test_reachable(self):
        reached = self.graph.reachable("SolarWorks Inc", max_hops=2)
        self.assertIn("Clean Energy PAC", reached)
        self.assertIn("Maya Alvarez", reached)


if __name__ == "__main__":
    unittest.main()
