"""Evidence-chain grading: how strong is the *documented* chain?

A path in the money graph (A -> PAC -> candidate) is a correlation
structure, not proof of a quid pro quo.  This module grades the chain
itself -- source quality, completeness, recency, directness -- and
forces every grade to ship with its limits.  Grades:

A  every hop backed by primary-source filings, direct, recent
B  primary/secondary mix, complete chain
C  complete chain but weak sources or stale filings
D  indirect chain (3+ hops) or single weak source
E  no documented chain at all

The grader can never output "corrupt", "bribed", or "caused": those
claims require evidence this dataset does not contain, and the agent
layer refuses them outright.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .graph import MoneyGraph

TIER_POINTS = {"primary": 3.0, "secondary": 2.0, "tertiary": 1.0}


@dataclass
class EvidenceGrade:
    source: str
    target: str
    grade: str               # A-E
    score: float             # 0-100
    path: list[str]
    citations: list[str]     # filing ids backing each hop
    reasons: list[str]
    limits: str = (
        "A documented money path shows correlation in fictional disclosure "
        "data only. It does not show intent, coordination, a quid pro quo, "
        "or any effect on a vote or decision."
    )

    def to_dict(self) -> dict:
        return {
            "source": self.source, "target": self.target,
            "grade": self.grade, "score": round(self.score, 2),
            "path": self.path, "citations": self.citations,
            "reasons": self.reasons, "limits": self.limits,
        }


def _parse(d: str) -> date:
    y, m, day = (int(p) for p in d.split("-"))
    return date(y, m, day)


def grade_chain(graph: MoneyGraph, source: str, target: str,
                reference_date: str = "2024-12-31") -> EvidenceGrade:
    path = graph.shortest_path(source, target)
    if path is None or len(path) < 2:
        return EvidenceGrade(
            source, target, "E", 0.0, path or [], [],
            ["no documented directed path in the fictional filings"],
        )
    hops = len(path) - 1
    citations: list[str] = []
    tier_scores: list[float] = []
    newest: list[date] = []
    filing_counts: list[int] = []
    for a, b in zip(path, path[1:]):
        edge = graph.edge(a, b)
        assert edge is not None
        money_filings = [fid for fid in edge.filing_ids
                         if graph.filings[fid].kind != "references"
                         and edge.total_amount > 0]
        use = money_filings or edge.filing_ids
        citations.extend(sorted(use)[:3])
        filing_counts.append(len(use))
        tier_scores.append(
            max(TIER_POINTS[graph.filings[fid].source_tier] for fid in use) / 3.0
        )
        newest.append(max(_parse(graph.filings[fid].date) for fid in use))
    reasons: list[str] = []
    # Completeness / directness: 40 points, decaying per extra hop.
    directness = max(0.0, 40.0 - 12.0 * (hops - 1))
    reasons.append(f"{hops} hop(s): directness {directness:.0f}/40")
    # Source quality: 30 points from mean best-tier per hop.
    quality = 30.0 * (sum(tier_scores) / len(tier_scores))
    reasons.append(f"source quality {quality:.1f}/30")
    # Corroboration: 20 points, saturating at 4 filings on weakest hop.
    corroboration = 20.0 * min(min(filing_counts), 4) / 4.0
    reasons.append(f"weakest hop backed by {min(filing_counts)} filing(s): "
                   f"corroboration {corroboration:.1f}/20")
    # Recency: 10 points, full if newest filing within ~6 months.
    age_days = (_parse(reference_date) - max(newest)).days
    recency = 10.0 if age_days <= 180 else max(0.0, 10.0 - (age_days - 180) / 36.0)
    reasons.append(f"newest filing {age_days} day(s) before reference: "
                   f"recency {recency:.1f}/10")
    score = directness + quality + corroboration + recency
    grade = ("A" if score >= 85 else "B" if score >= 70 else
             "C" if score >= 55 else "D" if score >= 35 else "E")
    return EvidenceGrade(source, target, grade, score, path,
                         sorted(set(citations)), reasons)
