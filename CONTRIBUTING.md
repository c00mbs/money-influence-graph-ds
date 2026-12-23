# Contributing

Thanks for your interest. This project has a few non-negotiable rules
that keep it trustworthy; everything else is open to improvement.

## Non-negotiables

1. **Fictional data only.** No real people, organisations, or filings
   in code, tests, docs, or examples.
2. **Correlation is not corruption.** No feature, label, or wording
   may present a money path, cluster, ranking, or anomaly as evidence
   of bribery, corruption, intent, or causation. The agent's refusal
   classes must not be weakened.
3. **Citations stay.** Factual agent answers must cite filing ids.
4. **Stdlib only.** No third-party runtime dependencies. If you think
   one is essential, open an issue first.
5. **Deterministic.** Seeded/sorted everything; tests and eval must
   produce identical output across runs.
6. **Measured claims.** New capabilities need labelled evaluation or
   tests importing the real modules — no unmeasured headline numbers.

## Workflow

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m money_influence_graph.evaluate
```

- Add tests for new behaviour in `tests/`, importing the real package.
- Update `docs/methodology.md` / `docs/results.md` when methods or
  measured numbers change, and keep the honest-limits sections honest.
- Keep thresholds/parameters in `config.example.json` (copy to
  `config.json` for local overrides; it is git-ignored) and in sync
  with code defaults.
- Small, focused pull requests with a clear description of what
  changed and how it was verified.

## Code style

- Python 3.10+, type hints, docstrings that explain *why*.
- Algorithms implemented from their definitions, with the definition
  cited in the docstring — readability over cleverness.
