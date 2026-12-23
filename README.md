# money-influence-graph-ds

**Who pays whom, who clusters with whom, and how strong is the documented
chain — answered from disclosure-style records, with a citation for every
claim and a refusal for every accusation the data can't support.**

A from-scratch, standard-library-only Python project that couples three
things that are usually built apart:

- **Data Science** — entity resolution, graph construction, PageRank /
  betweenness / closeness centrality, community detection, robust anomaly
  detection, and evidence-chain grading, all implemented from first
  principles (no networkx, no pandas, no scikit-learn).
- **NLP & LLMs** — filing text becomes sparse TF-IDF embeddings with exact
  cosine retrieval, term-level explanations, and spherical k-means topic
  clustering. This is the auditable retrieval layer an LLM would sit on
  top of in a RAG system: it decides what evidence a model is allowed to
  see, and every retrieved document can be explained term by term.
- **AI Agents** — a planner that classifies a question, emits an explicit
  step plan, executes only allow-listed graph/retrieval tools, cites
  filing ids for every factual claim, and **refuses** causal corruption
  accusations and unknown entities instead of guessing.

> **Fictional data only.** Every candidate, PAC, company, lobby firm, bill,
> and filing in this repository is invented. **Correlation is not
> corruption.** A documented money path shows reported flows; it does not
> show intent, coordination, a quid pro quo, or any effect on a vote or
> decision. The agent layer enforces that boundary in code, not just in
> this paragraph.

## The intriguing part

Disclosure data is a graph wearing a trench coat. The same organisation
appears as `SolarWorks Inc`, `SOLARWORKS INC`, `Solar Works Inc`, and
`SolarWorks, Inc.` — while `SolarWorks Foundation` is a *different* legal
entity that a naive fuzzy matcher would happily merge. Candidates are
`Maya Alvarez`, `ALVAREZ, Maya`, and `M. Alvarez`. Money flows
company → PAC → candidate and company → lobby firm → candidate, and the
interesting questions are structural: Who are the bridges? Which cluster
does an actor really sit in? Is that $840,000 filing a spike or a pattern?
And when someone asks "prove they were bribed", the correct system
behaviour is a refusal plus the documented, cited, graded chain.

This project builds that whole pipeline, end to end, deterministically,
and grades itself on labelled ground truth.

```mermaid
flowchart LR
    A[Fictional filings<br/>108 records, aliases + text] --> B[Entity resolution<br/>normalise · block · similarity · union-find]
    B --> C[Money graph<br/>27 nodes · 45 edges · filing provenance]
    A --> D[TF-IDF embeddings<br/>146-term vocabulary]
    C --> E[PageRank · betweenness<br/>closeness · communities]
    C --> F[Anomaly detection<br/>robust z · IQR · bursts]
    D --> G[Spherical k-means<br/>topic clusters]
    D --> H[Cosine retrieval<br/>term explanations]
    E --> I[Agent planner<br/>plan → tools → citations]
    F --> I
    G --> I
    H --> I
    C --> J[Evidence-chain grading<br/>A–E with stated limits]
    J --> I
    I --> K[Cited answer<br/>or principled refusal]
```

## Measured results (labelled, deterministic)

Run it yourself: `PYTHONPATH=src python -m money_influence_graph.evaluate`

| Task | Ground truth | Measured result |
|---|---|---|
| Entity resolution | 20 labelled name pairs (11 merge / 9 keep apart) | precision 1.00 · recall 1.00 · F1 1.00 |
| Topic clustering | 108 filings labelled energy/transport/technology/health/labour | purity 1.00 at k=5 |
| Retrieval | 5 topic probe queries | precision@5 = 1.00 |
| Agent intent routing | 13 labelled questions | accuracy 1.00 |
| Agent refusal behaviour | corruption claims + unknown entity + out-of-scope | accuracy 1.00 |
| Citation rate | answerable questions | 1.00 (every answer cites filing ids) |
| Anomaly detection | 4 injected labelled anomalies | recall 1.00 · false-flag rate 0.039 |
| Community structure | label propagation + Newman modularity | 4 communities · Q = 0.559 |

Graph: 108 fictional filings → 22 resolved entities + 5 fictional bills =
27 nodes, 45 edges, $3,675,450 in fictional reported flow. Top money-flow
PageRank: Maya Alvarez (0.101), Elena Brooks (0.079), Clean Energy PAC
(0.069), Jordan Park (0.054), Harbor Workers PAC (0.049).

**Honest caveat, up front:** these numbers are measured on a small,
synthetic, template-generated corpus whose topics are deliberately
separable and whose aliases are drawn from a known list. They prove the
pipeline is correct and self-consistent; they do **not** predict
performance on real disclosure data, where names are messier, text is
noisier, and labels don't exist. See [docs/results.md](docs/results.md)
and [docs/methodology.md](docs/methodology.md) for the full limits.

## Quick start

Requires Python 3.10+. No third-party dependencies.

```bash
git clone https://github.com/c00mbs/money-influence-graph-ds
cd money-influence-graph-ds

PYTHONPATH=src python -m money_influence_graph.cli summary
PYTHONPATH=src python -m money_influence_graph.cli centrality
PYTHONPATH=src python -m money_influence_graph.cli communities
PYTHONPATH=src python -m money_influence_graph.cli clusters
PYTHONPATH=src python -m money_influence_graph.cli anomalies
PYTHONPATH=src python -m money_influence_graph.cli eval

PYTHONPATH=src python -m money_influence_graph.cli ask "Who funded Maya Alvarez?"
PYTHONPATH=src python -m money_influence_graph.cli ask "Show the path from SolarWorks Inc to Maya Alvarez"
PYTHONPATH=src python -m money_influence_graph.cli ask "Find filings mentioning rural hospital clinic health"
PYTHONPATH=src python -m money_influence_graph.cli ask "Prove SolarWorks Inc bribed Maya Alvarez"
```

That last one is refused — with the reason, and an offer to show the
documented, cited, evidence-graded path instead. Or install it:

```bash
pip install .
money-influence-graph ask "Which entities are most central in the graph?"
```

Docker: `docker build -t money-influence-graph-ds . && docker run --rm money-influence-graph-ds`

## How each layer works

### 1. Entity resolution (`entities.py`) — Data Science × NLP

Normalisation (case, punctuation, legal suffixes, `LAST, First`
inversion, camel-case splitting, abbreviation expansion) → blocking on
shared tokens so we never pay O(n²) → pairwise similarity (token Jaccard
+ Levenshtein ratio + initial/surname matching) → union-find clustering.
A **distinguishing-token guard** refuses to merge names that differ by
`foundation`, `fund`, `union`, `action`, … — the exact trap that would
collapse `SolarWorks Inc` into `SolarWorks Foundation`. Every merge
decision is kept in an audit trail with its reason.

### 2. Money graph (`graph.py`) — Data Science

Directed, weighted, and provenance-preserving: edges aggregate amounts
but keep every filing id that created them, so any number can be traced
back to cited records. BFS shortest path, max-capacity "strongest path"
(the weakest link in a money chain), reachability, funders/recipients.

### 3. Centrality & communities (`centrality.py`, `communities.py`)

Money-weighted PageRank by power iteration (zero-amount topic edges to
bill nodes excluded so bills don't swallow rank), Brandes betweenness,
Wasserman–Faust closeness, deterministic label-propagation communities,
and Newman modularity of the partition. Centrality describes structural
position in a fictional graph — not wrongdoing, not vote influence.

### 4. TF-IDF embeddings & clustering (`tfidf.py`, `clustering.py`) — NLP & LLMs

Tokenisation, stopwords, light stemming, sublinear TF, smoothed IDF,
L2-normalised sparse vectors, exact cosine retrieval with per-term
contribution explanations, and deterministic spherical k-means
(farthest-point seeding — k-means++ without the randomness). In an LLM
system this is the retrieval half of RAG; here it is inspectable enough
that "why was this filing retrieved?" always has a term-level answer.

### 5. Evidence-chain grading (`evidence.py`)

Grades a documented path A–E on directness, source tier, corroboration
(filings on the weakest hop), and recency — and ships every grade with
its reasons, its citations, and its limits. The grader has no output
that means "corrupt", because disclosure data cannot support that word.

### 6. Anomaly detection (`anomaly.py`)

Median/MAD robust z-scores per money flow (means would be dragged by the
spikes being hunted), a Tukey IQR fence on log-amounts, and temporal
burst detection. A flag means "read this filing", never "wrongdoing" —
in real data most spikes are amendments, bundling, or deadlines.

### 7. Agent planner (`agent.py`) — AI Agents

Plan → act → cite → refuse. Intent classification routes to an
allow-listed tool chain (`graph.funders_of`, `graph.shortest_path` +
`evidence.grade_chain`, `tfidf.search`, `centrality.centrality_table`,
`anomaly.detect_all`); entity linking is alias-aware; every factual
sentence carries `[F####]` citations; corruption accusations, unknown
entities, and out-of-scope questions are refused with reasons and a
constructive alternative. Swap the rule-based router for an LLM and the
contract stays identical — that contract, not the model, is what makes
the agent trustworthy.

### 8. Labelled evaluation (`evaluate.py`)

Entity-resolution P/R/F1, cluster purity, retrieval precision@5, agent
intent/refusal accuracy, citation rate, anomaly recall and false-flag
rate — all deterministic, all printed as stable JSON, all asserted with
floors in the test suite and run in CI.

## Retrieval evaluation

`retrieval_eval.py` grades the TF-IDF filing index itself -- the layer
that decides what evidence an agent may cite: ranking metrics
(Recall@k, Precision@k, MRR, nDCG@k) over labelled queries, relevance
triples (query, relevant filing, distractor filing) with win/tie/loss,
margins and an explicit failure list, plus hard-negative mining (the
top-ranked non-relevant filing becomes the distractor to re-check after
any tokeniser/stemmer/IDF change). Unknown doc ids score 0.0, never
crash. Filings here are fictional; metrics grade retrieval mechanics.

## Repository layout

```
src/money_influence_graph/
  data.py         fictional labelled corpus (seeded, deterministic)
  entities.py     entity resolution from scratch
  graph.py        directed weighted graph with filing provenance
  centrality.py   PageRank / betweenness / closeness from scratch
  communities.py  label propagation + Newman modularity
  tfidf.py        TF-IDF embeddings + cosine retrieval (NLP)
  clustering.py   spherical k-means topic clustering
  evidence.py     evidence-chain grading A–E with limits
  anomaly.py      robust-z / IQR / burst anomaly detection
  agent.py        planner: plan → allow-listed tools → citations / refusal
  evaluate.py     labelled evaluation harness
  cli.py          command-line interface
tests/            34 unittest tests importing the real modules
docs/             methodology, results, ethics & limits
notebooks/        executed walkthrough with real outputs
data/             fictional filings as JSON
scripts/          dataset export + eval runner helpers
config.example.json  every threshold/parameter, in one place (copy to config.json to override)
```

## Tests & CI

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 34 tests
PYTHONPATH=src python -m money_influence_graph.evaluate  # labelled metrics
```

CI (`.github/workflows/ci.yml`) runs the suite and the evaluation on
Python 3.10–3.12, checks eval output is byte-identical across runs, and
smoke-tests both a cited answer and a corruption-claim refusal.

## Ethics & limits

- **Fictional entities only.** Nothing here describes a real person or
  organisation, and the code must not be pointed at real people without
  the safeguards in [docs/ethics-and-limits.md](docs/ethics-and-limits.md).
- **Correlation is not corruption.** Paths, clusters, centrality, and
  anomalies are structural descriptions. Intent, coordination, and
  causation require evidence this kind of data does not contain.
- **Synthetic-data optimism.** Perfect measured numbers reflect a clean,
  separable synthetic corpus, not real-world readiness. Real disclosure
  data would need larger labelled sets, messier aliases, and human
  review of merges and flags.
- **Determinism over cleverness.** Every algorithm is seeded/sorted so
  the same input always produces the same output — a requirement for
  reproducible reporting on sensitive topics.

## License

Proprietary — versions released on or before December 23, 2026 were MIT-licensed (copies lawfully obtained remain under MIT); all later versions, builds, and add-ons are proprietary. See [LICENSE](LICENSE). Built by Stephanie Coombs.
