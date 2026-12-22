# Results

Measured on the fictional corpus (seed 42) by
`python -m money_influence_graph.evaluate`. Reproduce before quoting.

## Headline numbers

| Metric | Value | Ground truth |
|---|---|---|
| Filings / resolved entities / nodes / edges | 108 / 22 / 27 / 45 | generated corpus |
| Fictional reported flow | $3,675,450 | sum of filing amounts |
| Entity resolution precision / recall / F1 | 1.00 / 1.00 / 1.00 | 20 labelled pairs |
| Topic cluster purity (k=5) | 1.00 | 108 topic labels |
| Retrieval precision@5 | 1.00 | 5 probe queries |
| Agent intent accuracy | 1.00 | 13 labelled queries |
| Agent refusal accuracy | 1.00 | incl. 2 corruption claims |
| Citation rate (answerable) | 1.00 | filing-id citations present |
| Anomaly recall | 1.00 (4/4 injected) | `F-ANOM-1..4` |
| Anomaly false-flag rate | 0.039 (4/104 ordinary) | robust-z flags |
| Communities / modularity | 4 / Q = 0.559 | label propagation |

Top money-flow PageRank: Maya Alvarez 0.101, Elena Brooks 0.079,
Clean Energy PAC 0.069, Jordan Park 0.054, Harbor Workers PAC 0.049.
Clean Energy PAC is also the largest fictional money hub
($1,185,128 in, inflated by the injected $840,000 anomaly filing —
which is itself a finding the anomaly detector flags).

## What these numbers do and don't mean

They **do** show: the resolver handles the alias phenomena it claims to
handle (inversion, initials, suffixes, spacing, abbreviations) and
respects the distinguishing-token guard; the graph metrics are
implemented correctly enough to recover the planted structure
(energy/port/tech/health clusters, PAC bridges); retrieval and
clustering recover the planted topics; the agent routes, cites, and
refuses as specified; the anomaly detectors catch the planted spike
and burst.

They **do not** show real-world performance. The corpus is small
(108 filings), template-generated, and topically separable by
construction — purity and precision@5 of 1.00 are properties of the
synthetic data as much as of the algorithms. Alias lists are known in
advance; real disclosure names include typos, transliterations,
subsidiaries, and shared surnames that this resolver has never seen.
Agent queries are 13 hand-written examples, not an adversarial test
set. Treat every perfect number here as "pipeline verified", not
"problem solved".

## Findings worth noticing (fictional, but structurally realistic)

1. **The anomaly inflates the hub.** Clean Energy PAC's in-flow is
   dominated by one injected filing. Any "top recipients" reporting
   that doesn't run anomaly detection first will mislead.
2. **Communities ≠ topics.** Label propagation finds 4 communities for
   5 topics: port + labour merge (shared PAC), and one lobby firm is
   pulled into the health cluster by its strongest tie despite also
   serving energy. Structural clusters and text clusters answer
   different questions; the project keeps both.
3. **Betweenness tells a different story than PageRank.** Candidates
   top PageRank (money sinks); PACs/lobby firms top betweenness
   (bridges). Reporting only one ranking would misdescribe the graph.
4. **False flags are informative.** The 4 false-flagged filings are
   jitter extremes in tight flows — exactly the review burden a real
   deployment would tune thresholds against.

## Determinism

Tests and evaluation were run three times with identical output
(34 tests passing; eval JSON byte-identical). CI enforces the same
property on every push.
