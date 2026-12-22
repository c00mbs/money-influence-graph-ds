"""Centrality measures from scratch: PageRank, betweenness, closeness.

No networkx.  Each algorithm is implemented from its definition so the
maths is auditable -- important when a ranking could be misread as an
accusation.  Centrality describes position in a fictional disclosure
graph; it does not measure wrongdoing, influence over votes, or intent.
"""

from __future__ import annotations

from collections import deque

from .graph import MoneyGraph


def pagerank(graph: MoneyGraph, damping: float = 0.85,
             max_iter: int = 200, tol: float = 1e-10,
             weighted: bool = True) -> dict[str, float]:
    """PageRank by power iteration with dangling-node redistribution.

    Transition probabilities are proportional to edge amount when
    ``weighted`` (money-weighted random walk), uniform otherwise.
    Deterministic: nodes are always processed in sorted order.
    """
    nodes = graph.node_names()
    n = len(nodes)
    if n == 0:
        return {}
    rank = {node: 1.0 / n for node in nodes}
    out_weight = {node: graph.weighted_out_degree(node) for node in nodes}
    # Money-flow PageRank: zero-amount topic edges (recipient -> bill)
    # are excluded from transitions, so bill nodes do not become sinks
    # that swallow rank meant to describe money position.
    money_neighbours = {
        node: [t for t in graph.out_neighbours(node)
               if graph.edges[(node, t)].total_amount > 0]
        for node in nodes
    }
    for _ in range(max_iter):
        dangling = sum(rank[node] for node in nodes if not money_neighbours[node])
        new = {node: (1.0 - damping) / n + damping * dangling / n for node in nodes}
        for source in nodes:
            neighbours = money_neighbours[source]
            if not neighbours:
                continue
            for target in neighbours:
                if weighted and out_weight[source] > 0:
                    share = graph.edges[(source, target)].total_amount / out_weight[source]
                else:
                    share = 1.0 / len(neighbours)
                new[target] += damping * rank[source] * share
        delta = sum(abs(new[node] - rank[node]) for node in nodes)
        rank = new
        if delta < tol:
            break
    total = sum(rank.values())
    return {node: rank[node] / total for node in nodes}


def degree_centrality(graph: MoneyGraph) -> dict[str, dict[str, float]]:
    n = max(len(graph) - 1, 1)
    result = {}
    for node in graph.node_names():
        in_deg = len(graph.in_neighbours(node))
        out_deg = len(graph.out_neighbours(node))
        result[node] = {
            "in_degree": in_deg / n,
            "out_degree": out_deg / n,
            "weighted_in_usd": graph.weighted_in_degree(node),
            "weighted_out_usd": graph.weighted_out_degree(node),
        }
    return result


def betweenness_centrality(graph: MoneyGraph) -> dict[str, float]:
    """Brandes' algorithm on the directed unweighted graph, normalised."""
    nodes = graph.node_names()
    centrality = {node: 0.0 for node in nodes}
    for source in nodes:
        stack: list[str] = []
        predecessors: dict[str, list[str]] = {node: [] for node in nodes}
        sigma = {node: 0.0 for node in nodes}
        sigma[source] = 1.0
        dist = {node: -1 for node in nodes}
        dist[source] = 0
        queue: deque[str] = deque([source])
        while queue:
            node = queue.popleft()
            stack.append(node)
            for nxt in graph.out_neighbours(node):
                if dist[nxt] < 0:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
                if dist[nxt] == dist[node] + 1:
                    sigma[nxt] += sigma[node]
                    predecessors[nxt].append(node)
        delta = {node: 0.0 for node in nodes}
        while stack:
            node = stack.pop()
            for pred in predecessors[node]:
                if sigma[node]:
                    delta[pred] += (sigma[pred] / sigma[node]) * (1.0 + delta[node])
            if node != source:
                centrality[node] += delta[node]
    n = len(nodes)
    scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
    return {node: centrality[node] * scale for node in nodes}


def closeness_centrality(graph: MoneyGraph) -> dict[str, float]:
    """Wasserman-Faust closeness on outgoing reachability."""
    nodes = graph.node_names()
    n = len(nodes)
    result: dict[str, float] = {}
    for source in nodes:
        dist = {source: 0}
        queue: deque[str] = deque([source])
        while queue:
            node = queue.popleft()
            for nxt in graph.out_neighbours(node):
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        reached = len(dist) - 1
        total = sum(d for node, d in dist.items() if node != source)
        if reached == 0 or total == 0 or n <= 1:
            result[source] = 0.0
        else:
            result[source] = (reached / (n - 1)) * (reached / total)
    return result


def centrality_table(graph: MoneyGraph) -> list[dict]:
    """One ranked row per node combining every measure above."""
    pr = pagerank(graph)
    bc = betweenness_centrality(graph)
    cc = closeness_centrality(graph)
    dc = degree_centrality(graph)
    rows = []
    for node in graph.node_names():
        rows.append({
            "entity": node,
            "entity_type": graph.nodes[node].entity_type,
            "pagerank": round(pr[node], 6),
            "betweenness": round(bc[node], 6),
            "closeness": round(cc[node], 6),
            "weighted_in_usd": round(dc[node]["weighted_in_usd"], 2),
            "weighted_out_usd": round(dc[node]["weighted_out_usd"], 2),
        })
    return sorted(rows, key=lambda r: (-r["pagerank"], r["entity"]))
