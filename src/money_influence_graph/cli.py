"""Command-line interface: explore the fictional graph, ask the agent.

Examples
--------
    python -m money_influence_graph.cli summary
    python -m money_influence_graph.cli centrality
    python -m money_influence_graph.cli communities
    python -m money_influence_graph.cli clusters
    python -m money_influence_graph.cli anomalies
    python -m money_influence_graph.cli ask "Who funded Maya Alvarez?"
    python -m money_influence_graph.cli ask "Prove SolarWorks Inc bribed Maya Alvarez"
    python -m money_influence_graph.cli eval
"""

from __future__ import annotations

import argparse
import json

from .agent import MoneyGraphAgent
from .anomaly import detect_all
from .centrality import centrality_table
from .clustering import cluster_report
from .communities import community_report
from .data import generate_filings
from .evaluate import evaluate_all
from .graph import build_graph
from .tfidf import TfidfIndex

BANNER = ("money-influence-graph-ds -- FICTIONAL data only. "
          "Correlation is not corruption or causation.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="money-influence-graph", description=BANNER)
    parser.add_argument("--seed", type=int, default=42)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("summary", "centrality", "communities", "clusters",
                 "anomalies", "eval"):
        sub.add_parser(name)
    ask = sub.add_parser("ask")
    ask.add_argument("query")
    args = parser.parse_args(argv)

    filings = generate_filings(seed=args.seed)
    graph, _ = build_graph(filings)
    print(BANNER)
    if args.command == "summary":
        print(json.dumps(graph.summary(), indent=2, sort_keys=True))
    elif args.command == "centrality":
        for row in centrality_table(graph):
            print(f"{row['entity']:<32} {row['entity_type']:<12} "
                  f"PR {row['pagerank']:.4f}  BC {row['betweenness']:.4f}  "
                  f"in ${row['weighted_in_usd']:>12,.0f}  "
                  f"out ${row['weighted_out_usd']:>12,.0f}")
    elif args.command == "communities":
        print(json.dumps(community_report(graph), indent=2, sort_keys=True))
    elif args.command == "clusters":
        index = TfidfIndex([(f.filing_id, f.text) for f in filings])
        labels = {f.filing_id: f.topic for f in filings}
        print(json.dumps(cluster_report(index, labels), indent=2, sort_keys=True))
    elif args.command == "anomalies":
        for anomaly in detect_all(filings):
            print(f"[{anomaly.filing_id}] {anomaly.detector}: {anomaly.detail}")
    elif args.command == "eval":
        print(json.dumps(evaluate_all(seed=args.seed), indent=2, sort_keys=True))
    elif args.command == "ask":
        result = MoneyGraphAgent(graph, filings).answer(args.query)
        print(f"intent={result.intent} refused={result.refused}")
        print("plan:", " -> ".join(step.tool for step in result.plan))
        print(result.answer)
        if result.citations:
            print("citations:", " ".join(f"[{c}]" for c in result.citations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
