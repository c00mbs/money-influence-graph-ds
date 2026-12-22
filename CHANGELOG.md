# Changelog

All notable changes to this project are documented here.
Format follows Keep a Changelog; versions follow Semantic Versioning.

## Unreleased
- Retrieval evaluation (`retrieval_eval.py`): ranking metrics, relevance triples, hard-negative mining for the filing TF-IDF index.

## [0.1.0] - 2026-12-22

### Added

- Fictional, labelled disclosure corpus: 108 filings, 22 entities,
  5 bills, 5 topics, injected labelled anomalies, deterministic seed.
- Entity resolution from scratch: normalisation, blocking, Jaccard +
  Levenshtein similarity, initial/surname matching,
  distinguishing-token guard, union-find clustering with audit trail.
- Directed weighted money graph with filing-level provenance, BFS
  shortest path, max-capacity strongest path, reachability.
- Centrality from scratch: money-weighted PageRank (power iteration),
  Brandes betweenness, Wasserman–Faust closeness.
- Community detection: deterministic label propagation + Newman
  modularity.
- NLP layer: TF-IDF embeddings, exact cosine retrieval with term-level
  explanations, spherical k-means topic clustering.
- Evidence-chain grading A–E with reasons, citations, and stated
  limits (correlation, never corruption).
- Anomaly detection: robust median/MAD z-scores, log-IQR fence,
  temporal bursts.
- Agent planner: intent routing, alias-aware entity linking, explicit
  plans, allow-listed tools, cited answers, principled refusals for
  causal accusations / unknown entities / out-of-scope questions.
- Labelled evaluation harness (entity P/R/F1, cluster purity,
  retrieval precision@5, agent intent/refusal accuracy, citation
  rate, anomaly recall/false-flag rate) with deterministic JSON.
- CLI, 34-test unittest suite importing the real modules, GitHub
  Actions CI (tests + eval + determinism diff + CLI smoke tests),
  Dockerfile, config, methodology/results/ethics docs, executed
  notebook with real outputs.
