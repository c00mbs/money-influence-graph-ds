"""Anomaly detection from scratch: robust z-scores, IQR fences, bursts.

Three complementary detectors over the fictional filings:

1. Amount outliers per (donor, recipient) flow using median + MAD
   robust z-scores (means/standard deviations would be dragged by the
   very spikes we are hunting).
2. Global IQR fence on log-amounts.
3. Temporal bursts: many filings from one donor inside a short window.

An anomaly is a prompt to read the filing, not an accusation.  In real
disclosure data most spikes are amendments, bundling, or deadlines.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .data import Filing
from .entities import resolve_entities


@dataclass
class Anomaly:
    filing_id: str
    detector: str
    score: float
    detail: str

    def to_dict(self) -> dict:
        return {"filing_id": self.filing_id, "detector": self.detector,
                "score": round(self.score, 3), "detail": self.detail}


def _parse(d: str) -> date:
    y, m, day = (int(p) for p in d.split("-"))
    return date(y, m, day)


def robust_zscores(values: list[float]) -> list[float]:
    """Modified z-scores: 0.6745 * (x - median) / MAD."""
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median([abs(v - median) for v in values])
    if mad == 0:
        return [0.0] * len(values)
    return [0.6745 * (v - median) / mad for v in values]


def amount_anomalies(filings: list[Filing], threshold: float = 3.5) -> list[Anomaly]:
    resolution = resolve_entities(
        [n for f in filings for n in (f.donor_raw, f.recipient_raw)]
    )
    by_flow: dict[tuple[str, str], list[Filing]] = defaultdict(list)
    for f in filings:
        key = (resolution.canonical(f.donor_raw), resolution.canonical(f.recipient_raw))
        by_flow[key].append(f)
    anomalies: list[Anomaly] = []
    for (donor, recipient), flow in sorted(by_flow.items()):
        if len(flow) < 4:
            continue
        amounts = [f.amount_usd for f in flow]
        for filing, z in zip(flow, robust_zscores(amounts)):
            if z >= threshold:
                anomalies.append(Anomaly(
                    filing.filing_id, "robust_z_amount", z,
                    f"${filing.amount_usd:,.0f} from {donor} to {recipient} "
                    f"vs flow median ${statistics.median(amounts):,.0f}",
                ))
    return sorted(anomalies, key=lambda a: (-a.score, a.filing_id))


def iqr_anomalies(filings: list[Filing], k: float = 1.5) -> list[Anomaly]:
    """Tukey fence on log10 amounts (amounts are heavy-tailed)."""
    if len(filings) < 8:
        return []
    logs = sorted(math.log10(max(f.amount_usd, 1.0)) for f in filings)
    def quantile(p: float) -> float:
        idx = p * (len(logs) - 1)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return logs[lo] if lo == hi else logs[lo] + (logs[hi] - logs[lo]) * (idx - lo)
    q1, q3 = quantile(0.25), quantile(0.75)
    fence = q3 + k * (q3 - q1)
    return [
        Anomaly(f.filing_id, "iqr_log_amount", math.log10(max(f.amount_usd, 1.0)) - fence,
                f"${f.amount_usd:,.0f} above log-IQR fence")
        for f in filings if math.log10(max(f.amount_usd, 1.0)) > fence
    ]


def burst_anomalies(filings: list[Filing], window_days: int = 7,
                    min_count: int = 3) -> list[Anomaly]:
    """Same resolved donor filing >= min_count times within window_days."""
    resolution = resolve_entities([f.donor_raw for f in filings])
    by_donor: dict[str, list[Filing]] = defaultdict(list)
    for f in filings:
        by_donor[resolution.canonical(f.donor_raw)].append(f)
    anomalies: list[Anomaly] = []
    flagged: set[str] = set()
    for donor, donor_filings in sorted(by_donor.items()):
        ordered = sorted(donor_filings, key=lambda f: (f.date, f.filing_id))
        for i, filing in enumerate(ordered):
            window = [
                g for g in ordered[i:]
                if (_parse(g.date) - _parse(filing.date)).days < window_days
                and g.recipient_raw == filing.recipient_raw
            ]
            if len(window) >= min_count:
                for g in window:
                    if g.filing_id not in flagged:
                        flagged.add(g.filing_id)
                        anomalies.append(Anomaly(
                            g.filing_id, "temporal_burst", float(len(window)),
                            f"{len(window)} filings from {donor} to "
                            f"{g.recipient_raw} within {window_days} days",
                        ))
    return sorted(anomalies, key=lambda a: a.filing_id)


def detect_all(filings: list[Filing]) -> list[Anomaly]:
    """Union of detectors, one row per (filing, detector)."""
    combined = amount_anomalies(filings) + iqr_anomalies(filings) + burst_anomalies(filings)
    return sorted(combined, key=lambda a: (a.filing_id, a.detector))
