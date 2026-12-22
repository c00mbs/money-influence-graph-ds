"""Entity resolution from scratch (stdlib only).

Why this matters: disclosure data spells the same organisation five
ways.  Graph data science on unresolved names silently splits one
actor into five nodes and every centrality number after that is wrong.
This module implements the classic pipeline explicitly:

1. Normalisation (case, punctuation, legal suffixes, name inversion,
   initial expansion, camel-case splitting, abbreviation expansion).
2. Blocking (only compare names sharing a token / initial signature,
   so we never pay O(n^2) on a large corpus).
3. Pairwise similarity (token Jaccard + Levenshtein ratio + a
   containment guard that keeps "SolarWorks Inc" apart from
   "SolarWorks Foundation").
4. Union-Find clustering of accepted pairs into canonical entities,
   with a full audit trail of every merge decision.

NLP note: normalisation here is deliberately rule-based and inspectable.
An LLM could propose aliases, but a merge that changes graph structure
must be reproducible and explainable -- so proposals would still have
to pass this deterministic scorer.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

LEGAL_SUFFIXES = {
    "inc", "llc", "co", "corp", "corporation", "ltd", "company",
    "grp",  # handled by abbreviation expansion first; kept as safety net
}
ABBREVIATIONS = {
    "grp": "group",
    "pac": "pac",
    "p": "",   # from P.A.C. after punctuation stripping -> handled below
    "sam": "samuel",
    "samuel": "samuel",
}
# Tokens that, when they are the *only* difference, mean a different
# legal entity rather than a spelling variant.
DISTINGUISHING_TOKENS = {
    "foundation", "fund", "union", "local", "action", "trust",
    "institute", "association", "committee",
}


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def split_camel(text: str) -> str:
    """'SolarWorks' -> 'Solar Works'; 'GreenGrid' -> 'Green Grid'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)


def normalize_name(raw: str) -> str:
    """Canonical surface form used for all comparisons."""
    text = _strip_accents(raw).strip()
    # "ALVAREZ, Maya" -> "Maya ALVAREZ"
    if "," in text:
        last, first = [p.strip() for p in text.split(",", 1)]
        text = f"{first} {last}"
    text = split_camel(text)
    text = text.lower()
    text = text.replace("p.a.c.", "pac").replace("p.a.c", "pac")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    tokens: list[str] = []
    for tok in text.split():
        tok = ABBREVIATIONS.get(tok, tok)
        if not tok or tok in LEGAL_SUFFIXES:
            continue
        tokens.append(tok)
    # Join single-letter fragments from initials: "m alvarez" stays,
    # but "p a c" would already have been handled above.
    return " ".join(tokens)


def tokens_of(raw: str) -> tuple[str, ...]:
    return tuple(normalize_name(raw).split())


def levenshtein(a: str, b: str) -> int:
    """Classic DP edit distance, O(len(a)*len(b)) time, O(len(b)) space."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _is_initial_match(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    """'m alvarez' vs 'maya alvarez': surname equal, initial matches."""
    if len(short) != len(long) or not short:
        return False
    surname_ok = short[-1] == long[-1]
    first_ok = (
        short[0] == long[0]
        or (len(short[0]) == 1 and long[0].startswith(short[0]))
        or (len(long[0]) == 1 and short[0].startswith(long[0]))
    )
    middle_ok = all(
        x == y or (len(x) == 1 and y.startswith(x)) or (len(y) == 1 and x.startswith(y))
        for x, y in zip(short[1:-1], long[1:-1])
    )
    return surname_ok and first_ok and middle_ok


@dataclass(frozen=True)
class PairDecision:
    name_a: str
    name_b: str
    score: float
    merge: bool
    reason: str


def pair_similarity(raw_a: str, raw_b: str) -> PairDecision:
    """Score one candidate pair; every decision carries its reason."""
    na, nb = normalize_name(raw_a), normalize_name(raw_b)
    ta, tb = tuple(na.split()), tuple(nb.split())
    if na == nb:
        return PairDecision(raw_a, raw_b, 1.0, True, "identical after normalisation")
    # Squashed comparison catches SolarWorks/Solar Works, Northstar/North Star.
    if na.replace(" ", "") == nb.replace(" ", ""):
        return PairDecision(raw_a, raw_b, 0.99, True, "identical ignoring word spacing")
    if _is_initial_match(ta, tb):
        return PairDecision(raw_a, raw_b, 0.95, True, "initial + surname match")
    set_a, set_b = set(ta), set(tb)
    # Distinguishing-token guard: an extra 'foundation'/'fund'/'union'
    # is a different legal entity, not a typo.
    extra = (set_a ^ set_b) & DISTINGUISHING_TOKENS
    jac = jaccard(set_a, set_b)
    lev = levenshtein_ratio(na, nb)
    score = 0.55 * jac + 0.45 * lev
    if extra:
        return PairDecision(
            raw_a, raw_b, round(min(score, 0.49), 4), False,
            f"distinguishing token differs: {sorted(extra)}",
        )
    # Containment: one name fully inside the other with only a generic
    # extra token (e.g. dropped 'energy') is still not auto-merged --
    # it needs a high overall score.
    merge = score >= 0.82
    reason = f"jaccard={jac:.3f} levenshtein_ratio={lev:.3f}"
    return PairDecision(raw_a, raw_b, round(score, 4), merge, reason)


class UnionFind:
    """Disjoint-set union with path compression (from scratch)."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic: lexicographically smaller root wins.
            lo, hi = sorted([ra, rb])
            self.parent[hi] = lo


@dataclass
class ResolutionResult:
    canonical_of: dict[str, str]          # raw name -> canonical display name
    clusters: dict[str, list[str]]        # canonical -> sorted raw aliases
    decisions: list[PairDecision] = field(default_factory=list)

    def canonical(self, raw: str) -> str:
        return self.canonical_of.get(raw, raw)


def _block_keys(raw: str) -> set[str]:
    toks = tokens_of(raw)
    keys = {t for t in toks if len(t) > 2}
    if toks:
        keys.add("surname:" + toks[-1])
        keys.add("squash:" + "".join(toks)[:6])
    return keys


def resolve_entities(raw_names: list[str]) -> ResolutionResult:
    """Resolve raw spellings into canonical entities with an audit trail."""
    unique = sorted(set(raw_names))
    blocks: dict[str, list[str]] = {}
    for name in unique:
        for key in _block_keys(name):
            blocks.setdefault(key, []).append(name)
    compared: set[tuple[str, str]] = set()
    uf = UnionFind()
    for name in unique:
        uf.find(name)
    decisions: list[PairDecision] = []
    for key in sorted(blocks):
        members = sorted(set(blocks[key]))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair = (members[i], members[j])
                if pair in compared:
                    continue
                compared.add(pair)
                decision = pair_similarity(*pair)
                decisions.append(decision)
                if decision.merge:
                    uf.union(*pair)
    groups: dict[str, list[str]] = {}
    for name in unique:
        groups.setdefault(uf.find(name), []).append(name)
    canonical_of: dict[str, str] = {}
    clusters: dict[str, list[str]] = {}
    for members in groups.values():
        members_sorted = sorted(members)
        # Display name: cleanest spelling wins (no comma inversion, no
        # all-caps, no initials/abbreviations), then shortest, then
        # lexicographic -- fully deterministic.
        def _display_key(s: str) -> tuple:
            toks = s.replace(",", " ").split()
            return (
                "," in s,
                any(len(t.rstrip(".")) == 1 for t in toks),
                any(t.lower().rstrip(".") in {"grp", "co", "llc"} for t in toks),
                "." in s,
                s.isupper(),
                len(s),
                s,
            )

        display = sorted(members_sorted, key=_display_key)[0].strip()
        if display.isupper():  # full form in caps beats an abbreviation
            display = display.title().replace(" Pac", " PAC")
        display = re.sub(r"\s+", " ", display).rstrip(",")
        clusters[display] = members_sorted
        for member in members_sorted:
            canonical_of[member] = display
    return ResolutionResult(
        canonical_of=canonical_of,
        clusters=dict(sorted(clusters.items())),
        decisions=sorted(decisions, key=lambda d: (d.name_a, d.name_b)),
    )
