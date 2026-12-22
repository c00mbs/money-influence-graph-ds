# Methodology

How the pipeline works, why each method was chosen, and where each one
breaks. Everything is Python standard library, implemented from the
definitions, deterministic under a fixed seed.

## 1. Data

`data.py` generates 108 fictional filings from 26 fictional money flows
(company/nonprofit/union → PAC/lobby firm → candidate, plus grants),
each repeated 4 rounds with seeded amount jitter (0.7×–1.3×), a random
alias spelling per mention, a fictional 2024 date, a source tier
(primary/secondary/tertiary), a fictional bill, and templated free text
drawn from five labelled topic vocabularies (energy, transport,
technology, health, labour). Four labelled anomalies are injected: one
20× amount spike (`F-ANOM-1`, $840,000) and a 3-filing burst inside a
week (`F-ANOM-2..4`). Ground truth shipped with the corpus: topic label
per filing, 20 labelled entity pairs, 13 labelled agent queries.

Why synthetic: the methods (resolution, graph metrics, retrieval,
agent refusal) can be tested end to end with known answers, and no real
person is described. The cost is realism — see Results for what that
does to the numbers.

## 2. Entity resolution

Pipeline: normalise → block → score pairs → union-find.

- **Normalisation**: accent stripping, `LAST, First` inversion,
  camel-case splitting (`SolarWorks` → `solar works`), lower-casing,
  `P.A.C.` → `pac`, punctuation removal, legal-suffix removal
  (`inc`, `llc`, `co`, …), abbreviation expansion (`grp` → `group`,
  `sam` → `samuel`).
- **Blocking**: candidate pairs must share a content token, a surname
  key, or a squashed-prefix key. This avoids O(n²) comparisons on large
  corpora while keeping every plausible alias pair.
- **Pair scoring**: identical-after-normalisation and
  identical-ignoring-spacing merge immediately; initial+surname
  (`M. Alvarez` = `Maya Alvarez`) merges; otherwise a weighted blend of
  token Jaccard (0.55) and Levenshtein ratio (0.45) must reach 0.82.
- **Distinguishing-token guard**: if the symmetric difference contains
  `foundation`, `fund`, `union`, `local`, `action`, `trust`,
  `institute`, `association`, or `committee`, the pair never merges.
  This encodes domain knowledge — those words denote a different legal
  entity, not a spelling variant — and is the single most important
  rule in the resolver.
- **Clustering**: union-find with deterministic root choice; display
  name is the cleanest alias (no comma inversion, no initials or
  abbreviations, then shortest). Every pair decision is retained with
  its reason for audit.

Failure modes on real data: shared surnames with matching initials
(two different "J. Park"s), transliteration variants, name changes,
and subsidiaries that share distinguishing tokens. A production system
would add address/identifier features and human review for merges near
the threshold.

## 3. Graph construction

Resolved entities become nodes (typed: candidate, pac, company,
nonprofit, lobby_firm, union); fictional bills are added as `bill`
nodes linked from recipients by zero-amount `references` edges so topic
structure is reachable without polluting money totals. Edges aggregate
amount, count, kinds, topics, and date range — and retain every filing
id. Provenance is non-negotiable: it is what lets the agent cite.

Paths: BFS for fewest hops; a max-capacity Dijkstra variant for the
"strongest path" (maximise the bottleneck edge — the weakest link in a
money chain is the honest summary of its strength).

## 4. Centrality

- **PageRank**: power iteration, damping 0.85, money-weighted
  transitions, dangling-node redistribution, zero-amount topic edges
  excluded from transitions (otherwise bill sinks swallow rank).
  Converges to L1 change < 1e-10.
- **Betweenness**: Brandes' algorithm, directed, unweighted,
  normalised by (n−1)(n−2). PACs and lobby firms score here because
  they bridge donors and candidates.
- **Closeness**: Wasserman–Faust on outgoing reachability (handles
  disconnected directed graphs honestly).

Interpretation discipline: centrality is position in a reported-flow
graph. A high-PageRank candidate is a well-funded candidate in the
fictional data. It is not a measure of influence over votes, and the
code/docs never phrase it that way.

## 5. Communities

Deterministic label propagation on the undirected weighted graph
(topic edges given a nominal weight): sorted node sweeps, each node
adopts the label with the highest total neighbour weight, ties broken
lexicographically. Partition quality is reported as Newman modularity
Q. Result: 4 communities, Q = 0.559 — an energy cluster, a
port/labour cluster, a technology cluster, and a health cluster (with
one lobby firm pulled across by its strongest tie, which is exactly the
kind of boundary case modularity reporting should surface). Communities
describe disclosure structure, not coordination.

## 6. NLP: TF-IDF embeddings, retrieval, clustering

- Tokenise → stopword removal (including corpus boilerplate like
  "fictional disclosure reports") → light suffix stemming.
- Sublinear TF (1 + log tf), smoothed IDF, L2-normalised sparse
  vectors. Vocabulary: 146 terms.
- Retrieval is exact cosine over all documents (fine at this scale;
  an inverted index is built and would be the candidate-generation
  step at larger scale). Each hit carries per-term contribution
  explanations — the audit trail an LLM/RAG layer needs.
- Clustering is spherical k-means (cosine geometry) with deterministic
  farthest-point seeding, k = 5. Purity is measured against the hidden
  topic labels only after clustering.

This layer is the classical, inspectable counterpart of neural
embeddings: weaker semantics, perfect explainability. The interface
(embed → cosine → top-k with citations) is the same one a dense
embedding model would plug into.

## 7. Evidence-chain grading

For a directed path A → … → B, grade A–E from: directness (40 pts,
decaying per extra hop), source quality (30 pts, best tier per hop),
corroboration (20 pts, filings on the weakest hop, saturating at 4),
recency (10 pts vs a reference date). Every grade ships reasons,
citations, and a fixed limits statement. There is deliberately no
grade, label, or code path that outputs a corruption/causation claim.

## 8. Anomaly detection

Three detectors, unioned: per-flow median/MAD robust z-scores
(threshold 3.5; robust because the spikes themselves would corrupt a
mean/std detector), a Tukey IQR fence on log10 amounts (amounts are
heavy-tailed), and temporal bursts (≥3 filings, same donor→recipient,
within 7 days). Flags mean "read this filing". Known false flags on the
fictional corpus: 4 ordinary filings whose jittered amounts are extreme
relative to a tight flow median — a realistic reminder that anomaly
detectors trade recall against review burden.

## 9. Agent planner

Intent classification (rule-based) → entity linking (alias-aware
mention matching, longest-match preference so `SolarWorks Foundation`
isn't swallowed by `SolarWorks`) → explicit plan → allow-listed tools
only → cited answer or refusal. Refusal classes: causal/corruption
accusations, unknown entities, out-of-scope questions, empty
retrieval. The design point is the contract — plan, tools, citations,
refusal — which is model-agnostic: an LLM router could replace the
rules without weakening any guarantee, because guarantees live in the
tool allow-list and the citation requirement, not in the router.

## 10. Evaluation

Labelled tasks only; no metric is reported without ground truth.
Entity pairs (P/R/F1), cluster purity, retrieval precision@5, agent
intent + refusal accuracy, citation rate, anomaly recall + false-flag
rate. Deterministic JSON output; CI diffs two runs byte-for-byte.
