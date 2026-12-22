# Ethics & Limits

## The core rule

**Correlation is not corruption.** A documented money path, a shared
community, a high centrality ranking, or an anomalous amount is a
structural description of reported flows. None of them — alone or
together — shows intent, coordination, a quid pro quo, or an effect on
any vote or decision. This repository enforces that rule in three
places: the evidence grader has no corruption output, the agent
refuses causal accusations, and every report carries its limits.

## Fictional data

All entities and filings are invented, generated from templates with a
fixed seed. Any resemblance to real people or organisations is
coincidental and unintended. Do not present outputs from this code as
findings about real people.

## If this were pointed at real disclosure data

Minimum safeguards before any real-world use:

1. **Primary sources only, cited per claim** — every number traceable
   to a filing a reader can open.
2. **Human review of entity merges** near the similarity threshold;
   a wrong merge defames by graph structure.
3. **Right of reply / correction path** for anyone described.
4. **No causal language** without evidence beyond the money graph
   (communications, timelines, decision records) reviewed by a human.
5. **Anomaly flags are review prompts**, never published accusations.
6. **Uncertainty on the page**: source tier, filing age, and
   corroboration shown next to every chain, as the evidence grader
   already does.

## Known limitations

- Synthetic, separable topics → optimistic NLP metrics.
- Alias phenomena limited to a known list; no typo/transliteration
  stress test, no same-name-different-person disambiguation.
- Rule-based agent router: paraphrases outside its patterns fall to
  refusal (safe, but limited). An LLM router would need the same
  allow-list/citation contract to stay safe.
- Graph is static (one fictional year); no temporal edge decay,
  no amendment/correction handling, no negative filings.
- Amounts are taken at face value; no inflation, bundling, or
  in-kind adjustment.
- Small scale: exact cosine retrieval and O(n²) modularity are fine
  at 27 nodes / 108 documents and would need indexing/sampling at
  real disclosure scale.

## What this project is for

A verifiable, dependency-free demonstration that the full stack —
resolution, graph science, NLP retrieval/clustering, evidence grading,
anomaly detection, and a citing/refusing agent — can be built
transparently, measured honestly, and kept on the right side of the
correlation/corruption line.
