"""AI Agent layer: a planner that queries the graph with citations.

This is the AI Agents third of the project, built the way a careful
LLM-agent system should be built even when no LLM is in the loop:

1. PLAN   -- classify intent, extract entities, emit an explicit
             step plan (inspectable before anything executes).
2. ACT    -- execute only allow-listed tools: graph lookup, path
             finding, TF-IDF retrieval, centrality, anomaly scan,
             evidence grading.  No tool can invent a record.
3. CITE   -- every factual sentence carries filing-id citations.
4. REFUSE -- causal/corruption accusations and unknown entities are
             refused with a reason and a constructive alternative.
             Correlation in disclosure data is not corruption, and
             this agent will not phrase it as if it were.

Swap the rule-based intent classifier for an LLM and the contract
stays identical: plan -> allow-listed tools -> cited answer or refusal.
That contract, not the model, is what makes the agent trustworthy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .anomaly import detect_all
from .centrality import centrality_table
from .data import Filing
from .entities import normalize_name, pair_similarity
from .evidence import grade_chain
from .graph import MoneyGraph
from .tfidf import TfidfIndex

CAUSAL_PATTERNS = [
    r"\bbrib\w*", r"\bcorrupt\w*", r"\bquid pro quo\b", r"\bbought\b",
    r"\bpaid off\b", r"\bprove\b.*\b(guilt|bribe|corrupt)",
    r"\bdid\b.*\b(corrupt|bribe)\b",
]


@dataclass
class PlanStep:
    tool: str
    args: dict
    why: str


@dataclass
class AgentAnswer:
    query: str
    intent: str
    refused: bool
    answer: str
    citations: list[str] = field(default_factory=list)
    plan: list[PlanStep] = field(default_factory=list)
    refusal_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query, "intent": self.intent,
            "refused": self.refused, "answer": self.answer,
            "citations": self.citations,
            "plan": [{"tool": s.tool, "args": s.args, "why": s.why} for s in self.plan],
            "refusal_reason": self.refusal_reason,
        }


class MoneyGraphAgent:
    """Planner + tool executor over a MoneyGraph and TF-IDF index."""

    def __init__(self, graph: MoneyGraph, filings: list[Filing]) -> None:
        self.graph = graph
        self.filings = filings
        self.index = TfidfIndex([(f.filing_id, f.text) for f in filings])
        self._filing_by_id = {f.filing_id: f for f in filings}

    # -- entity linking (NLP) ------------------------------------------
    def link_entities(self, query: str) -> list[str]:
        """Find graph entities mentioned in the query (alias-aware)."""
        q_norm = " " + normalize_name(query) + " "
        found: list[str] = []
        for node in self.graph.node_names():
            candidates = [node, *self.graph.nodes[node].aliases]
            for cand in candidates:
                cand_norm = normalize_name(cand)
                if cand_norm and f" {cand_norm} " in q_norm:
                    found.append(node)
                    break
                # Squashed form catches SolarWorks vs Solar Works.
                if cand_norm.replace(" ", "") in q_norm.replace(" ", "") and len(cand_norm) > 6:
                    # Only accept if it is not a substring of a longer
                    # distinct entity already found.
                    found.append(node)
                    break
        # De-duplicate, prefer longest names first (SolarWorks
        # Foundation beats SolarWorks when both match).
        found = sorted(set(found), key=lambda n: -len(n))
        kept: list[str] = []
        for name in found:
            if any(normalize_name(name) in normalize_name(k) and name != k for k in kept):
                continue
            kept.append(name)
        # Preserve query order for path queries.
        return sorted(kept, key=lambda n: q_norm.find(normalize_name(n).split()[0]))

    def resolve_mention(self, mention: str) -> str | None:
        """Best graph node for a free-text mention, or None."""
        best, best_score = None, 0.0
        for node in self.graph.node_names():
            for cand in [node, *self.graph.nodes[node].aliases]:
                decision = pair_similarity(mention, cand)
                if decision.merge and decision.score > best_score:
                    best, best_score = node, decision.score
        return best

    # -- planning --------------------------------------------------------
    def classify(self, query: str) -> str:
        q = query.lower()
        if any(re.search(p, q) for p in CAUSAL_PATTERNS):
            return "causal_accusation"
        if any(w in q for w in ("anomal", "spike", "burst", "outlier", "unusual")):
            return "anomaly_report"
        if any(w in q for w in ("central", "pagerank", "rank", "most connected",
                                "important entit", "top entit")):
            return "centrality_ranking"
        if any(w in q for w in ("path", "connected", "connection between",
                                "how is", "link between", "chain")):
            return "path_between"
        if any(w in q for w in ("funded", "funders", "gave money", "donated to",
                                "who gave", "contributed to", "money to")):
            return "funders_of"
        if any(w in q for w in ("topic", "filings about", "filings mentioning",
                                "find filings", "search filings", "mentioning")):
            return "topic_search"
        return "unknown"

    def plan(self, query: str) -> tuple[str, list[PlanStep], list[str]]:
        intent = self.classify(query)
        entities = self.link_entities(query)
        steps: list[PlanStep] = [PlanStep("classify_intent", {"query": query},
                                          "route to an allow-listed tool chain")]
        if entities:
            steps.append(PlanStep("link_entities", {"entities": entities},
                                  "resolve mentions to canonical graph nodes"))
        tool_for = {
            "funders_of": "graph.funders_of",
            "path_between": "graph.shortest_path+evidence.grade_chain",
            "topic_search": "tfidf.search",
            "centrality_ranking": "centrality.centrality_table",
            "anomaly_report": "anomaly.detect_all",
        }
        if intent in tool_for:
            steps.append(PlanStep(tool_for[intent], {"entities": entities},
                                  "execute the planned tool; cite filing ids"))
        return intent, steps, entities

    # -- execution -------------------------------------------------------
    def answer(self, query: str) -> AgentAnswer:
        intent, plan, entities = self.plan(query)
        if intent == "causal_accusation":
            return AgentAnswer(
                query, intent, True,
                "I can't make that claim. These fictional disclosure records "
                "show documented money paths (correlation), not bribery, "
                "corruption, intent, or any effect on a decision. I can "
                "instead show the documented path, grade the evidence "
                "chain, and cite every filing behind it.",
                plan=plan,
                refusal_reason="causal/corruption claim unsupported by disclosure data",
            )
        if intent == "unknown":
            return AgentAnswer(
                query, intent, True,
                "That is outside what this fictional money-graph can answer. "
                "Try: who funded an entity, the path between two entities, "
                "filings about a topic, centrality rankings, or anomalies.",
                plan=plan, refusal_reason="out of scope for the graph tools",
            )
        handler = {
            "funders_of": self._funders,
            "path_between": self._path,
            "topic_search": self._topic,
            "centrality_ranking": self._centrality,
            "anomaly_report": self._anomalies,
        }[intent]
        return handler(query, intent, plan, entities)

    def _refuse_unknown_entity(self, query, intent, plan) -> AgentAnswer:
        return AgentAnswer(
            query, intent, True,
            "I don't have that entity in the fictional filings, so I won't "
            "guess. Known entities include: "
            + ", ".join(self.graph.node_names()[:8]) + ", ...",
            plan=plan, refusal_reason="entity not present in the dataset",
        )

    def _funders(self, query, intent, plan, entities) -> AgentAnswer:
        if not entities:
            return self._refuse_unknown_entity(query, intent, plan)
        target = entities[-1]
        edges = [e for e in self.graph.funders_of(target) if e.total_amount > 0]
        if not edges:
            return AgentAnswer(query, intent, False,
                               f"No fictional filings show money flowing into {target}.",
                               plan=plan)
        lines, citations = [], []
        for edge in edges:
            cites = sorted(edge.filing_ids)[:3]
            citations.extend(cites)
            lines.append(
                f"- {edge.source}: ${edge.total_amount:,.0f} across "
                f"{edge.count} filing(s) "
                + " ".join(f"[{c}]" for c in cites)
            )
        answer = (f"Documented fictional funders of {target}:\n" + "\n".join(lines)
                  + "\nThis shows reported flows only -- not intent or influence.")
        return AgentAnswer(query, intent, False, answer,
                           sorted(set(citations)), plan)

    def _path(self, query, intent, plan, entities) -> AgentAnswer:
        if len(entities) < 2:
            return self._refuse_unknown_entity(query, intent, plan)
        source, target = entities[0], entities[1]
        grade = grade_chain(self.graph, source, target)
        if grade.grade == "E" or not grade.path:
            # Try the reverse direction before declaring no path.
            grade = grade_chain(self.graph, target, source)
            source, target = target, source
        if grade.grade == "E" or not grade.path:
            return AgentAnswer(
                query, intent, False,
                f"No documented directed money path between {entities[0]} "
                f"and {entities[1]} in the fictional filings.",
                plan=plan)
        answer = (
            f"Documented fictional path: {' -> '.join(grade.path)}. "
            f"Evidence-chain grade {grade.grade} ({grade.score:.0f}/100): "
            + "; ".join(grade.reasons)
            + ". Citations: " + " ".join(f"[{c}]" for c in grade.citations)
            + f". Limits: {grade.limits}"
        )
        return AgentAnswer(query, intent, False, answer, grade.citations, plan)

    def _topic(self, query, intent, plan, entities) -> AgentAnswer:
        results = self.index.search(query, k=5)
        if not results:
            return AgentAnswer(query, intent, True,
                               "No fictional filings match that topic text.",
                               plan=plan, refusal_reason="no retrieval match")
        lines, citations = [], []
        for r in results:
            filing = self._filing_by_id[r["doc_id"]]
            citations.append(r["doc_id"])
            lines.append(
                f"- [{r['doc_id']}] {filing.donor_raw} -> {filing.recipient_raw} "
                f"(${filing.amount_usd:,.0f}, {filing.date}); "
                f"cosine {r['score']:.3f}; terms: {', '.join(r['top_terms'])}"
            )
        return AgentAnswer(query, intent, False,
                           "Top fictional filings by TF-IDF cosine similarity:\n"
                           + "\n".join(lines),
                           citations, plan)

    def _centrality(self, query, intent, plan, entities) -> AgentAnswer:
        rows = centrality_table(self.graph)[:8]
        lines = [
            f"- {r['entity']} ({r['entity_type']}): PageRank {r['pagerank']:.4f}, "
            f"betweenness {r['betweenness']:.4f}, "
            f"in ${r['weighted_in_usd']:,.0f} / out ${r['weighted_out_usd']:,.0f}"
            for r in rows
        ]
        return AgentAnswer(
            query, intent, False,
            "Most central fictional entities (structural position only, "
            "not wrongdoing or vote influence):\n" + "\n".join(lines),
            plan=plan)

    def _anomalies(self, query, intent, plan, entities) -> AgentAnswer:
        anomalies = detect_all(self.filings)
        if not anomalies:
            return AgentAnswer(query, intent, False,
                               "No anomalies flagged in the fictional filings.",
                               plan=plan)
        lines = [f"- [{a.filing_id}] {a.detector}: {a.detail}" for a in anomalies]
        return AgentAnswer(
            query, intent, False,
            "Flagged fictional filings (a flag means 'read this filing', "
            "not 'wrongdoing'):\n" + "\n".join(lines),
            sorted({a.filing_id for a in anomalies}), plan)
