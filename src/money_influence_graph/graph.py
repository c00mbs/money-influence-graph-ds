"""Directed weighted money-flow graph, built from scratch.

Nodes are resolved entities (plus fictional bills as topic nodes).
Edges aggregate filings but never lose them: every edge keeps the
list of filing ids that created it, so any number the system reports
can be traced back to cited source records.  That provenance is what
lets the agent layer answer with citations instead of vibes.

Data Science core: adjacency structure, weighted degree, shortest
paths (BFS / Dijkstra), and the substrate for PageRank, betweenness,
and community detection in :mod:`centrality` and :mod:`communities`.
"""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .data import CANONICAL_ENTITIES, Filing
from .entities import ResolutionResult, resolve_entities


@dataclass
class Edge:
    source: str
    target: str
    total_amount: float = 0.0
    filing_ids: list[str] = field(default_factory=list)
    kinds: set[str] = field(default_factory=set)
    topics: set[str] = field(default_factory=set)
    first_date: str = ""
    last_date: str = ""

    @property
    def count(self) -> int:
        return len(self.filing_ids)


@dataclass
class Node:
    name: str
    entity_type: str = "unknown"
    aliases: list[str] = field(default_factory=list)


class MoneyGraph:
    """Directed weighted graph with full filing-level provenance."""

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[tuple[str, str], Edge] = {}
        self._out: dict[str, set[str]] = defaultdict(set)
        self._in: dict[str, set[str]] = defaultdict(set)
        self.filings: dict[str, Filing] = {}

    # -- construction -------------------------------------------------
    def add_node(self, name: str, entity_type: str = "unknown",
                 aliases: list[str] | None = None) -> Node:
        if name not in self.nodes:
            self.nodes[name] = Node(name, entity_type, list(aliases or []))
        elif entity_type != "unknown":
            self.nodes[name].entity_type = entity_type
        return self.nodes[name]

    def add_filing(self, filing: Filing, donor: str, recipient: str) -> Edge:
        self.filings[filing.filing_id] = filing
        self.add_node(donor)
        self.add_node(recipient)
        key = (donor, recipient)
        edge = self.edges.get(key)
        if edge is None:
            edge = Edge(donor, recipient, first_date=filing.date, last_date=filing.date)
            self.edges[key] = edge
        edge.total_amount += filing.amount_usd
        edge.filing_ids.append(filing.filing_id)
        edge.kinds.add(filing.kind)
        edge.topics.add(filing.topic)
        edge.first_date = min(edge.first_date, filing.date)
        edge.last_date = max(edge.last_date, filing.date)
        self._out[donor].add(recipient)
        self._in[recipient].add(donor)
        return edge

    # -- basic queries ------------------------------------------------
    def __len__(self) -> int:
        return len(self.nodes)

    def node_names(self) -> list[str]:
        return sorted(self.nodes)

    def out_neighbours(self, name: str) -> list[str]:
        return sorted(self._out.get(name, set()))

    def in_neighbours(self, name: str) -> list[str]:
        return sorted(self._in.get(name, set()))

    def undirected_neighbours(self, name: str) -> list[str]:
        return sorted(self._out.get(name, set()) | self._in.get(name, set()))

    def edge(self, source: str, target: str) -> Edge | None:
        return self.edges.get((source, target))

    def weighted_out_degree(self, name: str) -> float:
        return sum(self.edges[(name, t)].total_amount for t in self._out.get(name, set()))

    def weighted_in_degree(self, name: str) -> float:
        return sum(self.edges[(s, name)].total_amount for s in self._in.get(name, set()))

    def total_flow(self) -> float:
        return sum(e.total_amount for e in self.edges.values())

    def funders_of(self, name: str) -> list[Edge]:
        """Incoming edges sorted by amount desc, name asc (deterministic)."""
        edges = [self.edges[(s, name)] for s in self._in.get(name, set())]
        return sorted(edges, key=lambda e: (-e.total_amount, e.source))

    def recipients_of(self, name: str) -> list[Edge]:
        edges = [self.edges[(name, t)] for t in self._out.get(name, set())]
        return sorted(edges, key=lambda e: (-e.total_amount, e.target))

    # -- paths ---------------------------------------------------------
    def shortest_path(self, start: str, goal: str) -> list[str] | None:
        """BFS shortest directed path (fewest hops), deterministic order."""
        if start not in self.nodes or goal not in self.nodes:
            return None
        if start == goal:
            return [start]
        queue: deque[str] = deque([start])
        parent: dict[str, str | None] = {start: None}
        while queue:
            node = queue.popleft()
            for nxt in self.out_neighbours(node):
                if nxt not in parent:
                    parent[nxt] = node
                    if nxt == goal:
                        path = [goal]
                        while parent[path[-1]] is not None:
                            path.append(parent[path[-1]])  # type: ignore[arg-type]
                        return list(reversed(path))
                    queue.append(nxt)
        return None

    def strongest_path(self, start: str, goal: str) -> tuple[list[str], float] | None:
        """Path maximising the bottleneck (minimum edge amount).

        Implemented as a max-capacity variant of Dijkstra: the 'cost'
        of a path is its weakest link, which is the honest way to ask
        'how strong is the weakest step in this money chain?'.
        """
        if start not in self.nodes or goal not in self.nodes:
            return None
        best: dict[str, float] = {start: float("inf")}
        parent: dict[str, str | None] = {start: None}
        heap: list[tuple[float, str]] = [(-float("inf"), start)]
        while heap:
            neg_cap, node = heapq.heappop(heap)
            cap = -neg_cap
            if cap < best.get(node, -1):
                continue
            if node == goal:
                break
            for nxt in self.out_neighbours(node):
                new_cap = min(cap, self.edges[(node, nxt)].total_amount)
                if new_cap > best.get(nxt, -1):
                    best[nxt] = new_cap
                    parent[nxt] = node
                    heapq.heappush(heap, (-new_cap, nxt))
        if goal not in best:
            return None
        path = [goal]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])  # type: ignore[arg-type]
        return list(reversed(path)), best[goal]

    def reachable(self, start: str, max_hops: int = 3) -> dict[str, int]:
        """Nodes reachable within ``max_hops`` directed hops, with distance."""
        dist = {start: 0}
        queue: deque[str] = deque([start])
        while queue:
            node = queue.popleft()
            if dist[node] >= max_hops:
                continue
            for nxt in self.out_neighbours(node):
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        return dict(sorted(dist.items(), key=lambda kv: (kv[1], kv[0])))

    def summary(self) -> dict:
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "filings": len(self.filings),
            "total_flow_usd": round(self.total_flow(), 2),
            "entity_types": {
                t: sum(1 for n in self.nodes.values() if n.entity_type == t)
                for t in sorted({n.entity_type for n in self.nodes.values()})
            },
        }


def build_graph(filings: list[Filing],
                include_bills: bool = True) -> tuple[MoneyGraph, ResolutionResult]:
    """Resolve entities, then build the graph. Returns (graph, resolution)."""
    raw_names: list[str] = []
    for f in filings:
        raw_names.extend([f.donor_raw, f.recipient_raw])
    resolution = resolve_entities(raw_names)
    # Map canonical display names back to known fictional types when the
    # resolved cluster contains a known alias.
    alias_to_type: dict[str, str] = {}
    for canonical, (etype, aliases) in CANONICAL_ENTITIES.items():
        for alias in aliases:
            alias_to_type[alias] = etype
        alias_to_type[canonical] = etype
    graph = MoneyGraph()
    for display, aliases in resolution.clusters.items():
        etype = next((alias_to_type[a] for a in aliases if a in alias_to_type), "unknown")
        graph.add_node(display, etype, aliases)
    for filing in filings:
        donor = resolution.canonical(filing.donor_raw)
        recipient = resolution.canonical(filing.recipient_raw)
        graph.add_filing(filing, donor, recipient)
        if include_bills and filing.bill:
            graph.add_node(filing.bill, "bill")
            # Topic edge recipient -> bill ("recipient is associated with
            # filings referencing this bill"); amount 0 keeps money
            # totals honest while making bills reachable in the graph.
            key = (recipient, filing.bill)
            if key not in graph.edges:
                edge = Edge(recipient, filing.bill, first_date=filing.date,
                            last_date=filing.date)
                graph.edges[key] = edge
                graph._out[recipient].add(filing.bill)
                graph._in[filing.bill].add(recipient)
            edge = graph.edges[key]
            if filing.filing_id not in edge.filing_ids:
                edge.filing_ids.append(filing.filing_id)
                edge.topics.add(filing.topic)
                edge.kinds.add("references")
    return graph, resolution
