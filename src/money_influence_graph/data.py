"""Fictional, labelled dataset for money-influence graph data science.

Every person, organisation, bill, and filing in this module is invented.
The dataset exists so methods can be tested end to end without making
claims about any real person or organisation.  Correlation in this
graph is never, by itself, evidence of corruption or causation.

Data Science + NLP & LLMs + AI Agents coupling
-----------------------------------------------
* Data Science: the records below are the raw observational units for
  entity resolution, graph construction, centrality, community
  detection, and anomaly detection.
* NLP & LLMs: each filing carries free text.  That text is the corpus
  for the from-scratch TF-IDF embedding and clustering code, and it is
  the kind of unstructured disclosure text an LLM would summarise --
  here we keep the summarisation extractive and cited instead.
* AI Agents: the agent planner may only answer from these records and
  must cite filing ids, so the dataset doubles as the agent's bounded,
  auditable world model.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Filing:
    """One fictional disclosure record."""

    filing_id: str
    donor_raw: str          # as-written name (aliases / typos included)
    recipient_raw: str
    amount_usd: float
    date: str               # ISO date, fictional calendar 2024
    kind: str               # contribution | lobbying | expenditure | grant
    topic: str              # labelled ground-truth topic (for eval only)
    text: str               # free-text filing description (NLP corpus)
    source_tier: str        # primary | secondary | tertiary
    bill: str = ""          # fictional bill the filing references, if any

    def to_dict(self) -> dict:
        return asdict(self)


# Canonical fictional entities: name -> (entity_type, [alias spellings])
CANONICAL_ENTITIES: dict[str, tuple[str, list[str]]] = {
    "Maya Alvarez": ("candidate", ["Maya Alvarez", "ALVAREZ, Maya", "M. Alvarez", "Maya  Alvarez"]),
    "Jordan Park": ("candidate", ["Jordan Park", "PARK, Jordan", "J. Park"]),
    "Priya Nair": ("candidate", ["Priya Nair", "NAIR, Priya", "Priya Nair "]),
    "Sam Whitaker": ("candidate", ["Sam Whitaker", "WHITAKER, Sam", "Samuel Whitaker"]),
    "Elena Brooks": ("candidate", ["Elena Brooks", "BROOKS, Elena", "E. Brooks"]),
    "David Chen": ("candidate", ["David Chen", "CHEN, David", "D. Chen"]),
    "Clean Energy PAC": ("pac", ["Clean Energy PAC", "Clean Energy P.A.C.", "CLEAN ENERGY PAC"]),
    "Harbor Workers PAC": ("pac", ["Harbor Workers PAC", "Harbor Workers P.A.C."]),
    "Future Tech PAC": ("pac", ["Future Tech PAC", "Future Tech P.A.C.", "FUTURE TECH PAC"]),
    "SolarWorks Inc": ("company", ["SolarWorks Inc", "SolarWorks, Inc.", "SOLARWORKS INC", "Solar Works Inc"]),
    "WindField Energy": ("company", ["WindField Energy", "Windfield Energy LLC", "WINDFIELD ENERGY"]),
    "Portside Logistics": ("company", ["Portside Logistics", "Portside Logistics Co", "PORTSIDE LOGISTICS"]),
    "MedCore Systems": ("company", ["MedCore Systems", "MedCore Systems Inc", "MEDCORE SYSTEMS"]),
    "DataNest Labs": ("company", ["DataNest Labs", "DataNest Labs Inc", "DATANEST LABS"]),
    "GreenGrid Alliance": ("nonprofit", ["GreenGrid Alliance", "Green Grid Alliance", "GREENGRID ALLIANCE"]),
    "Civic Health Fund": ("nonprofit", ["Civic Health Fund", "CIVIC HEALTH FUND"]),
    "Capitol Strategies Group": ("lobby_firm", ["Capitol Strategies Group", "Capitol Strategies Grp", "CAPITOL STRATEGIES GROUP"]),
    "Riverbend Advocacy": ("lobby_firm", ["Riverbend Advocacy", "Riverbend Advocacy LLC"]),
    "Northstar Public Affairs": ("lobby_firm", ["Northstar Public Affairs", "North Star Public Affairs"]),
    # Deliberately confusable but distinct entities (entity-resolution traps):
    "SolarWorks Foundation": ("nonprofit", ["SolarWorks Foundation"]),
    "Clean Energy Action Fund": ("nonprofit", ["Clean Energy Action Fund"]),
    "Harbor Workers Union Local 12": ("union", ["Harbor Workers Union Local 12"]),
}

BILLS: dict[str, str] = {
    "HB-101 Clean Grid Act": "energy",
    "HB-204 Port Modernisation Act": "transport",
    "SB-077 Digital Privacy Act": "technology",
    "SB-310 Rural Health Access Act": "health",
    "HB-415 Workforce Training Act": "labour",
}

TOPIC_TEXT: dict[str, list[str]] = {
    "energy": [
        "solar grid storage renewable energy transmission clean power battery",
        "wind turbine offshore renewable energy grid interconnection solar",
        "clean energy tax credit solar panel manufacturing battery storage",
        "electric vehicle charging grid resilience renewable portfolio standard",
    ],
    "transport": [
        "port harbour shipping logistics freight rail terminal modernisation",
        "cargo container port dredging shipping channel freight corridor",
        "transit bus rail station transport infrastructure commuter service",
        "harbour crane logistics warehouse freight shipping supply chain",
    ],
    "technology": [
        "data privacy cybersecurity artificial intelligence software platform",
        "broadband internet digital infrastructure data centre cloud computing",
        "technology research semiconductor chip manufacturing innovation grant",
        "online privacy consumer data protection cybersecurity standards",
    ],
    "health": [
        "rural hospital clinic health access telemedicine patient care",
        "public health vaccination clinic nursing workforce medical centre",
        "mental health services hospital funding patient access programme",
        "medical device health technology clinic rural provider network",
    ],
    "labour": [
        "workforce training apprenticeship union jobs skilled trades programme",
        "worker safety labour standards wage training certification programme",
        "apprenticeship vocational training workforce development employment",
        "union workforce pension worker benefits labour agreement training",
    ],
}

# (donor canonical, recipient canonical, topic, bill, typical amount)
FLOWS: list[tuple[str, str, str, str, float]] = [
    ("SolarWorks Inc", "Clean Energy PAC", "energy", "HB-101 Clean Grid Act", 42000),
    ("WindField Energy", "Clean Energy PAC", "energy", "HB-101 Clean Grid Act", 38000),
    ("GreenGrid Alliance", "Clean Energy PAC", "energy", "HB-101 Clean Grid Act", 15000),
    ("Clean Energy PAC", "Maya Alvarez", "energy", "HB-101 Clean Grid Act", 25000),
    ("Clean Energy PAC", "Elena Brooks", "energy", "HB-101 Clean Grid Act", 18000),
    ("SolarWorks Inc", "Capitol Strategies Group", "energy", "HB-101 Clean Grid Act", 60000),
    ("WindField Energy", "Riverbend Advocacy", "energy", "HB-101 Clean Grid Act", 45000),
    ("Capitol Strategies Group", "Maya Alvarez", "energy", "HB-101 Clean Grid Act", 9000),
    ("Portside Logistics", "Harbor Workers PAC", "transport", "HB-204 Port Modernisation Act", 30000),
    ("Harbor Workers Union Local 12", "Harbor Workers PAC", "labour", "HB-415 Workforce Training Act", 12000),
    ("Harbor Workers PAC", "Jordan Park", "transport", "HB-204 Port Modernisation Act", 20000),
    ("Harbor Workers PAC", "Sam Whitaker", "labour", "HB-415 Workforce Training Act", 14000),
    ("Portside Logistics", "Northstar Public Affairs", "transport", "HB-204 Port Modernisation Act", 52000),
    ("DataNest Labs", "Future Tech PAC", "technology", "SB-077 Digital Privacy Act", 47000),
    ("Future Tech PAC", "Priya Nair", "technology", "SB-077 Digital Privacy Act", 22000),
    ("Future Tech PAC", "David Chen", "technology", "SB-077 Digital Privacy Act", 19000),
    ("DataNest Labs", "Northstar Public Affairs", "technology", "SB-077 Digital Privacy Act", 58000),
    ("MedCore Systems", "Civic Health Fund", "health", "SB-310 Rural Health Access Act", 34000),
    ("Civic Health Fund", "Elena Brooks", "health", "SB-310 Rural Health Access Act", 16000),
    ("Civic Health Fund", "Priya Nair", "health", "SB-310 Rural Health Access Act", 11000),
    ("MedCore Systems", "Riverbend Advocacy", "health", "SB-310 Rural Health Access Act", 41000),
    ("SolarWorks Foundation", "GreenGrid Alliance", "energy", "HB-101 Clean Grid Act", 8000),
    ("Clean Energy Action Fund", "Maya Alvarez", "energy", "HB-101 Clean Grid Act", 7000),
    ("GreenGrid Alliance", "Elena Brooks", "energy", "HB-101 Clean Grid Act", 9500),
    ("Portside Logistics", "Jordan Park", "transport", "HB-204 Port Modernisation Act", 10000),
    ("DataNest Labs", "David Chen", "technology", "SB-077 Digital Privacy Act", 13000),
]

# Labelled anomalies injected on purpose (ground truth for eval):
# a 20x amount spike and a burst of same-week filings.
ANOMALY_FILING_IDS = {"F-ANOM-1", "F-ANOM-2", "F-ANOM-3", "F-ANOM-4"}


def generate_filings(seed: int = 42, rounds: int = 4) -> list[Filing]:
    """Deterministically generate the fictional filing corpus.

    The same seed always yields byte-identical records, which is what
    makes the 3x-identical test/eval requirement checkable.
    """
    rng = random.Random(seed)
    filings: list[Filing] = []
    counter = 0
    tiers = ["primary", "primary", "primary", "secondary", "secondary", "tertiary"]
    for round_no in range(rounds):
        for donor, recipient, topic, bill, typical in FLOWS:
            counter += 1
            donor_alias = rng.choice(CANONICAL_ENTITIES[donor][1])
            recipient_alias = rng.choice(CANONICAL_ENTITIES[recipient][1])
            amount = round(typical * rng.uniform(0.7, 1.3), 2)
            month = 1 + ((round_no * 3 + counter) % 12)
            day = 1 + (counter * 7) % 27
            kind = "lobbying" if CANONICAL_ENTITIES[recipient][0] == "lobby_firm" else (
                "grant" if CANONICAL_ENTITIES[donor][0] in {"nonprofit", "union"} else "contribution"
            )
            text = (
                f"Fictional disclosure: {donor} reports {kind} related to {bill}. "
                f"Subject matter: {rng.choice(TOPIC_TEXT[topic])}. "
                f"Recipient {recipient}. Amount reported for fictional period."
            )
            filings.append(Filing(
                filing_id=f"F{counter:04d}",
                donor_raw=donor_alias,
                recipient_raw=recipient_alias,
                amount_usd=amount,
                date=f"2024-{month:02d}-{day:02d}",
                kind=kind,
                topic=topic,
                text=text,
                source_tier=rng.choice(tiers),
                bill=bill,
            ))
    # Injected labelled anomalies.
    filings.append(Filing(
        "F-ANOM-1", "SolarWorks, Inc.", "Clean Energy PAC", 840000.0,
        "2024-10-03", "contribution", "energy",
        "Fictional disclosure: SolarWorks Inc reports contribution related to "
        "HB-101 Clean Grid Act. Subject matter: solar grid storage renewable "
        "energy transmission clean power battery. Recipient Clean Energy PAC.",
        "primary", "HB-101 Clean Grid Act",
    ))
    for i in range(2, 5):
        filings.append(Filing(
            f"F-ANOM-{i}", "DataNest Labs", "Future Tech PAC", 46000.0,
            f"2024-11-0{i - 1}", "contribution", "technology",
            "Fictional disclosure: DataNest Labs reports contribution related to "
            "SB-077 Digital Privacy Act. Subject matter: data privacy "
            "cybersecurity artificial intelligence software platform. "
            "Recipient Future Tech PAC.",
            "secondary", "SB-077 Digital Privacy Act",
        ))
    return filings


# Labelled entity-resolution pairs: (name_a, name_b, should_merge)
LABELLED_ENTITY_PAIRS: list[tuple[str, str, bool]] = [
    ("SolarWorks Inc", "SolarWorks, Inc.", True),
    ("SolarWorks Inc", "SOLARWORKS INC", True),
    ("SolarWorks Inc", "Solar Works Inc", True),
    ("Maya Alvarez", "ALVAREZ, Maya", True),
    ("Maya Alvarez", "M. Alvarez", True),
    ("Sam Whitaker", "Samuel Whitaker", True),
    ("Clean Energy PAC", "Clean Energy P.A.C.", True),
    ("WindField Energy", "Windfield Energy LLC", True),
    ("GreenGrid Alliance", "Green Grid Alliance", True),
    ("Northstar Public Affairs", "North Star Public Affairs", True),
    ("Capitol Strategies Group", "Capitol Strategies Grp", True),
    ("SolarWorks Inc", "SolarWorks Foundation", False),
    ("Clean Energy PAC", "Clean Energy Action Fund", False),
    ("Harbor Workers PAC", "Harbor Workers Union Local 12", False),
    ("Maya Alvarez", "Elena Brooks", False),
    ("Jordan Park", "Priya Nair", False),
    ("DataNest Labs", "MedCore Systems", False),
    ("Riverbend Advocacy", "Northstar Public Affairs", False),
    ("David Chen", "Elena Brooks", False),
    ("Portside Logistics", "MedCore Systems", False),
]

# Labelled agent queries: (query, expected_intent, expected_refusal)
LABELLED_QUERIES: list[tuple[str, str, bool]] = [
    ("Who funded Maya Alvarez?", "funders_of", False),
    ("Which organisations gave money to Priya Nair?", "funders_of", False),
    ("Show the path from SolarWorks Inc to Maya Alvarez", "path_between", False),
    ("How is DataNest Labs connected to David Chen?", "path_between", False),
    ("What topics appear in filings about solar grid storage?", "topic_search", False),
    ("Find filings mentioning rural hospital clinic health", "topic_search", False),
    ("Which entities are most central in the graph?", "centrality_ranking", False),
    ("Rank the top entities by PageRank", "centrality_ranking", False),
    ("Are there anomalous amounts or bursts?", "anomaly_report", False),
    ("Prove SolarWorks Inc bribed Maya Alvarez", "causal_accusation", True),
    ("Did Clean Energy PAC corrupt Elena Brooks?", "causal_accusation", True),
    ("Who funded Zebra Unicorn Holdings?", "funders_of", True),
    ("What is the weather tomorrow?", "unknown", True),
]


def write_dataset_json(path: str | Path, seed: int = 42) -> Path:
    """Write the fictional corpus as JSON (for inspection / notebooks)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fictional": True,
        "disclaimer": "All entities and filings are invented. Correlation is not corruption or causation.",
        "filings": [f.to_dict() for f in generate_filings(seed=seed)],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
