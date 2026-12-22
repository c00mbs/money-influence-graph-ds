"""Labelled evaluation harness: every headline number is measured.

Four labelled tasks, all deterministic, all fictional:

1. Entity resolution -- precision / recall / F1 on labelled name pairs.
2. Topic clustering  -- purity of spherical k-means vs topic labels.
3. Retrieval         -- precision@5: do TF-IDF results share the
                        query's labelled topic?
4. Agent behaviour   -- intent accuracy + refusal accuracy on
                        labelled queries (including corruption claims
                        that must be refused).
5. Anomaly detection -- recall of the injected labelled anomalies and
                        the false-flag rate on ordinary filings.

Run:  python -m money_influence_graph.evaluate
Output is stable JSON; CI runs it and the test suite asserts floors.
"""

from __future__ import annotations

import json

from .agent import MoneyGraphAgent
from .anomaly import detect_all
from .clustering import cluster_report
from .communities import community_report
from .centrality import centrality_table
from .data import (ANOMALY_FILING_IDS, LABELLED_ENTITY_PAIRS,
                   LABELLED_QUERIES, generate_filings)
from .entities import pair_similarity
from .graph import build_graph
from .tfidf import TfidfIndex

RETRIEVAL_PROBES = [
    ("solar grid storage renewable energy", "energy"),
    ("port harbour shipping freight logistics", "transport"),
    ("data privacy cybersecurity software", "technology"),
    ("rural hospital clinic health patient", "health"),
    ("workforce training apprenticeship union", "labour"),
]


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate_all(seed: int = 42) -> dict:
    filings = generate_filings(seed=seed)
    graph, resolution = build_graph(filings)
    agent = MoneyGraphAgent(graph, filings)

    # 1. Entity resolution on labelled pairs.
    tp = fp = fn = tn = 0
    for a, b, should_merge in LABELLED_ENTITY_PAIRS:
        predicted = pair_similarity(a, b).merge
        if predicted and should_merge:
            tp += 1
        elif predicted and not should_merge:
            fp += 1
        elif not predicted and should_merge:
            fn += 1
        else:
            tn += 1
    entity_eval = {**_prf(tp, fp, fn), "tn": tn, "n_pairs": len(LABELLED_ENTITY_PAIRS)}

    # 2. Topic clustering purity.
    index = TfidfIndex([(f.filing_id, f.text) for f in filings])
    labels = {f.filing_id: f.topic for f in filings}
    clustering = cluster_report(index, labels, k=5)

    # 3. Retrieval precision@5 against labelled topics.
    precisions = []
    for query, topic in RETRIEVAL_PROBES:
        hits = index.search(query, k=5)
        precisions.append(
            sum(1 for h in hits if labels[h["doc_id"]] == topic) / max(len(hits), 1)
        )
    retrieval = {
        "precision_at_5": round(sum(precisions) / len(precisions), 4),
        "per_probe": [round(p, 4) for p in precisions],
        "vocabulary_size": index.vocabulary_size,
    }

    # 4. Agent intent + refusal accuracy.
    intent_correct = refusal_correct = cited = answerable = 0
    for query, expected_intent, expected_refusal in LABELLED_QUERIES:
        result = agent.answer(query)
        intent_correct += result.intent == expected_intent
        refusal_correct += result.refused == expected_refusal
        if not expected_refusal and expected_intent in {
                "funders_of", "path_between", "topic_search", "anomaly_report"}:
            answerable += 1
            cited += bool(result.citations)
    agent_eval = {
        "intent_accuracy": round(intent_correct / len(LABELLED_QUERIES), 4),
        "refusal_accuracy": round(refusal_correct / len(LABELLED_QUERIES), 4),
        "citation_rate_on_answerable": round(cited / answerable, 4) if answerable else 0.0,
        "n_queries": len(LABELLED_QUERIES),
    }

    # 5. Anomaly detection vs injected labels.
    flagged = {a.filing_id for a in detect_all(filings)}
    caught = flagged & ANOMALY_FILING_IDS
    ordinary = {f.filing_id for f in filings} - ANOMALY_FILING_IDS
    anomaly_eval = {
        "labelled_anomalies": len(ANOMALY_FILING_IDS),
        "caught": len(caught),
        "recall": round(len(caught) / len(ANOMALY_FILING_IDS), 4),
        "flagged_total": len(flagged),
        "false_flag_rate": round(len(flagged & ordinary) / len(ordinary), 4),
    }

    communities = community_report(graph)
    top = centrality_table(graph)[:5]
    return {
        "fictional_data": True,
        "disclaimer": "All entities/filings invented. Correlation is not corruption.",
        "graph": graph.summary(),
        "resolved_entities": len(resolution.clusters),
        "entity_resolution": entity_eval,
        "topic_clustering": {"purity": clustering["purity"], "k": clustering["k"],
                             "clusters": clustering["clusters"]},
        "retrieval": retrieval,
        "agent": agent_eval,
        "anomaly_detection": anomaly_eval,
        "communities": {"n_communities": communities["n_communities"],
                        "modularity": communities["modularity"]},
        "top_pagerank": [{"entity": r["entity"], "pagerank": r["pagerank"]} for r in top],
    }


def main() -> None:
    print(json.dumps(evaluate_all(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
