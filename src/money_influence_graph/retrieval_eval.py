"""Retrieval evaluation for the filing TF-IDF index.

``tfidf.TfidfIndex`` retrieves; ``evaluate.evaluate_all`` grades entity
resolution and graph tasks. This companion grades the retrieval layer
itself -- the layer that decides what evidence an agent is allowed to
cite -- with labelled queries and relevance triples:

* Ranking metrics over labelled queries (query -> relevant filing ids):
  Recall@k, Precision@k, MRR, binary nDCG@k, macro-averaged with
  per-query rows for regression tracing.
* Relevance triples (query, relevant_id, distractor_id): win/tie/loss,
  margin distribution, explicit failures. A distractor that out-scores
  the labelled filing is exactly how a citation goes wrong downstream.
* Hard-negative mining: for each labelled query, the top-ranked
  non-relevant filing becomes the distractor -- the confusable case
  worth re-checking after any tokeniser/stemmer/IDF change.

All filings in this repo are fictional and labelled as such; the metrics
grade the retrieval mechanics, not any real disclosure corpus.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .tfidf import TfidfIndex


@dataclass(frozen=True)
class RelevanceTriple:
    query: str
    relevant_id: str
    distractor_id: str

    def __post_init__(self):
        if not self.query.strip():
            raise ValueError("triple query must be non-empty")
        if self.relevant_id == self.distractor_id:
            raise ValueError("relevant_id and distractor_id must differ")


def ranking_metrics(ranked_ids, relevant_ids, ks=(1, 3, 5, 10)):
    """Recall/Precision@k, MRR, nDCG@k for one ranked list (binary gains)."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must be non-empty")
    ranked = list(ranked_ids)
    out = {}
    for k in ks:
        if k <= 0:
            raise ValueError("k must be positive")
        hits = sum(1 for rid in ranked[:k] if rid in relevant)
        out[f"recall@{k}"] = hits / len(relevant)
        out[f"precision@{k}"] = hits / k
        dcg = sum(1.0 / math.log2(i + 2)
                  for i, rid in enumerate(ranked[:k]) if rid in relevant)
        ideal = sum(1.0 / math.log2(i + 2)
                    for i in range(min(k, len(relevant))))
        out[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
    out["mrr"] = next((1.0 / (i + 1) for i, rid in enumerate(ranked)
                       if rid in relevant), 0.0)
    return out


def evaluate_index(index: TfidfIndex, labelled_queries, ks=(1, 3, 5, 10)):
    """Grade ``index`` over ``[{"query":..., "relevant_ids":[...]}]``."""
    if not labelled_queries:
        raise ValueError("labelled_queries must be non-empty")
    top_k = max(max(ks), 1)
    per_query = []
    for item in labelled_queries:
        ranked = [hit["doc_id"] for hit in index.search(item["query"], k=top_k)]
        metrics = ranking_metrics(ranked, item["relevant_ids"], ks=ks)
        per_query.append({"query": item["query"], "ranked_ids": ranked,
                          **{k: round(v, 6) for k, v in metrics.items()}})
    keys = [k for k in per_query[0] if k not in ("query", "ranked_ids")]
    macro = {k: round(sum(r[k] for r in per_query) / len(per_query), 6)
             for k in keys}
    return {"n_queries": len(per_query), "macro": macro,
            "per_query": per_query,
            "label": "fictional labelled filings — retrieval mechanics only"}


def _score_map(index: TfidfIndex, query: str) -> dict:
    """Exact cosine for every doc (search() filters zeros; triples need 0)."""
    q_vec = index.embed_query(query)
    return {doc_id: TfidfIndex.cosine(q_vec, index.vectors[doc_id])
            for doc_id in index.doc_ids}


def evaluate_triples(index: TfidfIndex, triples) -> dict:
    """Win/tie/loss + margins + failures for relevance triples."""
    triples = list(triples)
    if not triples:
        raise ValueError("triples must be non-empty")
    wins = ties = losses = 0
    margins, failures = [], []
    cache: dict[str, dict] = {}
    for triple in triples:
        if triple.query not in cache:
            cache[triple.query] = _score_map(index, triple.query)
        scores = cache[triple.query]
        rel = scores.get(triple.relevant_id, 0.0)
        dis = scores.get(triple.distractor_id, 0.0)
        margins.append(rel - dis)
        if rel > dis:
            wins += 1
        else:
            kind = "tie" if rel == dis else "loss"
            ties += kind == "tie"
            losses += kind == "loss"
            failures.append({
                "query": triple.query, "relevant_id": triple.relevant_id,
                "distractor_id": triple.distractor_id, "kind": kind,
                "relevant_score": round(rel, 6),
                "distractor_score": round(dis, 6)})
    n = len(triples)
    return {"n_triples": n, "wins": wins, "ties": ties, "losses": losses,
            "triple_accuracy": round((wins + 0.5 * ties) / n, 6),
            "mean_margin": round(sum(margins) / n, 6),
            "min_margin": round(min(margins), 6),
            "failures": failures}


def hard_negatives(index: TfidfIndex, labelled_queries, per_query=1):
    """Mine triples whose distractor is the most confusable non-relevant."""
    if per_query <= 0:
        raise ValueError("per_query must be positive")
    triples = []
    for item in labelled_queries:
        relevant = set(item["relevant_ids"])
        ranked = index.search(item["query"], k=len(index.doc_ids) or 1)
        distractors = [hit["doc_id"] for hit in ranked
                       if hit["doc_id"] not in relevant][:per_query]
        for relevant_id in sorted(relevant):
            for distractor_id in distractors:
                triples.append(RelevanceTriple(item["query"], relevant_id,
                                               distractor_id))
    return triples
