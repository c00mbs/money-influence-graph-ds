# Security Policy

## Scope

`money-influence-graph-ds` is a standard-library-only Python package
over fictional data. It makes no network calls, reads no credentials,
and executes no untrusted code. The agent layer only runs allow-listed
local tools over the bundled fictional corpus.

## Reporting a vulnerability

If you find a security issue (for example, a way to make the agent
emit uncited claims, bypass a refusal class, or execute arbitrary
code via crafted input), please open a private security advisory on
the GitHub repository or contact the maintainer directly rather than
filing a public issue with exploit details. You should expect an
acknowledgement within a few days.

## Design choices that matter for safety

- **No third-party dependencies** — nothing to supply-chain attack;
  `requirements.lock` records the empty set explicitly.
- **Refusal by construction** — corruption/causal claims, unknown
  entities, and out-of-scope questions are refused in code, with
  tests asserting the behaviour.
- **Citations required** — answerable factual answers must carry
  filing-id citations; the evaluation harness measures the rate.
- **Fictional data only** — the bundled corpus describes no real
  person or organisation.
- **Deterministic output** — same input, same output, so behaviour
  changes are visible in diffs and CI.
