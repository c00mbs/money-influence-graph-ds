"""money-influence-graph-ds: lobbying/campaign money graph data science.

Data Science + NLP & LLMs + AI Agents, coupled in one stdlib-only
package over a fully fictional, labelled disclosure dataset:

* Data Science -- entity resolution, graph construction, PageRank /
  betweenness / closeness, label-propagation communities, robust
  anomaly detection, evidence-chain grading.
* NLP & LLMs -- from-scratch TF-IDF embeddings, cosine retrieval with
  term-level explanations, spherical k-means topic clustering.  This
  is the auditable retrieval layer an LLM would sit on top of.
* AI Agents -- a planner that routes questions to allow-listed graph /
  retrieval tools, cites filing ids for every claim, and refuses
  causal corruption accusations the data cannot support.

Correlation is not corruption.  Every entity here is invented.
"""

from .agent import AgentAnswer, MoneyGraphAgent
from .data import Filing, generate_filings
from .entities import pair_similarity, resolve_entities
from .graph import MoneyGraph, build_graph
from .retrieval_eval import (RelevanceTriple, evaluate_index,
                             evaluate_triples, hard_negatives,
                             ranking_metrics)
from .tfidf import TfidfIndex

__version__ = "0.1.0"
__all__ = [
    "AgentAnswer", "Filing", "MoneyGraph", "MoneyGraphAgent",
    "TfidfIndex", "build_graph", "generate_filings",
    "pair_similarity", "resolve_entities", "RelevanceTriple",
    "evaluate_index", "evaluate_triples", "hard_negatives",
    "ranking_metrics",
]
