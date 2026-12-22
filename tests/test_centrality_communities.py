"""Centrality + community detection tests (real modules)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from money_influence_graph.centrality import (
    betweenness_centrality, centrality_table, closeness_centrality, pagerank)
from money_influence_graph.communities import (
    communities, community_report, modularity)
from money_influence_graph.data import generate_filings
from money_influence_graph.graph import MoneyGraph, build_graph


def tiny_graph() -> MoneyGraph:
    g = MoneyGraph()
    from money_influence_graph.data import Filing
    for i, (a, b) in enumerate([("A", "B"), ("B", "C"), ("A", "C")]):
        g.add_filing(Filing(f"T{i}", a, b, 100.0, "2024-01-01",
                            "contribution", "energy", "text", "primary"), a, b)
    return g


class TestCentrality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, _ = build_graph(generate_filings())

    def test_pagerank_sums_to_one_and_is_deterministic(self):
        pr1, pr2 = pagerank(self.graph), pagerank(self.graph)
        self.assertEqual(pr1, pr2)
        self.assertAlmostEqual(sum(pr1.values()), 1.0, places=6)
        self.assertTrue(all(v > 0 for v in pr1.values()))

    def test_pagerank_sink_gets_rank_on_tiny_graph(self):
        pr = pagerank(tiny_graph())
        self.assertGreater(pr["C"], pr["A"])

    def test_betweenness_bridge_node(self):
        bc = betweenness_centrality(self.graph)
        # PACs bridge donors and candidates, so at least one PAC has
        # strictly positive betweenness; pure sources have zero.
        self.assertGreater(bc["Clean Energy PAC"], 0)
        self.assertEqual(bc["SolarWorks Inc"], 0.0)

    def test_closeness_bounds(self):
        cc = closeness_centrality(self.graph)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in cc.values()))
        self.assertGreater(cc["SolarWorks Inc"], cc["Maya Alvarez"])

    def test_centrality_table_sorted(self):
        rows = centrality_table(self.graph)
        ranks = [r["pagerank"] for r in rows]
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertEqual(len(rows), len(self.graph))


class TestCommunities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, _ = build_graph(generate_filings())

    def test_partition_covers_every_node_once(self):
        partition = communities(self.graph)
        members = [m for group in partition.values() for m in group]
        self.assertEqual(sorted(members), self.graph.node_names())

    def test_deterministic_and_modular(self):
        self.assertEqual(communities(self.graph), communities(self.graph))
        report = community_report(self.graph)
        self.assertGreaterEqual(report["n_communities"], 3)
        # Real structure should beat a random partition (Q well above 0).
        self.assertGreater(report["modularity"], 0.3)
        self.assertLessEqual(report["modularity"], 1.0)

    def test_modularity_single_community_is_zero(self):
        partition = {"all": self.graph.node_names()}
        self.assertAlmostEqual(modularity(self.graph, partition), 0.0, places=6)

    def test_energy_actors_cluster_together(self):
        partition = communities(self.graph)
        home = next(m for m in partition.values() if "Maya Alvarez" in m)
        self.assertIn("Clean Energy PAC", home)


if __name__ == "__main__":
    unittest.main()
