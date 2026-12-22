"""Community detection from scratch: deterministic label propagation
plus Newman modularity scoring of the resulting partition.

Label propagation is usually randomised; here node order and tie-breaks
are fully deterministic (sorted order, smallest label wins ties), so
the same graph always yields the same communities -- a requirement for
reproducible reporting.  Communities describe clusters of fictional
disclosure activity (e.g. an energy cluster, a port cluster); they are
not evidence of coordination.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .graph import MoneyGraph


def _undirected_weights(graph: MoneyGraph) -> dict[str, dict[str, float]]:
    weights: dict[str, dict[str, float]] = {n: defaultdict(float) for n in graph.node_names()}  # type: ignore[assignment]
    for (source, target), edge in graph.edges.items():
        w = edge.total_amount if edge.total_amount > 0 else 1000.0  # topic edges
        weights[source][target] += w
        weights[target][source] += w
    return {n: dict(v) for n, v in weights.items()}


def label_propagation(graph: MoneyGraph, max_iter: int = 100) -> dict[str, str]:
    """Return node -> community label (label = a member node's name)."""
    weights = _undirected_weights(graph)
    labels = {node: node for node in graph.node_names()}
    for _ in range(max_iter):
        changed = False
        for node in graph.node_names():  # sorted: deterministic sweep
            neighbour_weights: Counter[str] = Counter()
            for neighbour, w in sorted(weights[node].items()):
                neighbour_weights[labels[neighbour]] += w
            if not neighbour_weights:
                continue
            # Highest total weight; ties -> lexicographically smallest label.
            best = sorted(neighbour_weights.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break
    return labels


def communities(graph: MoneyGraph) -> dict[str, list[str]]:
    labels = label_propagation(graph)
    groups: dict[str, list[str]] = defaultdict(list)
    for node, label in labels.items():
        groups[label].append(node)
    # Rename each community after its lexicographically first member so
    # labels are stable even if propagation internals change.
    renamed = {sorted(members)[0]: sorted(members) for members in groups.values()}
    return dict(sorted(renamed.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def modularity(graph: MoneyGraph, partition: dict[str, list[str]]) -> float:
    """Newman modularity Q of ``partition`` on the undirected weighted graph.

    Q in [-0.5, 1]; higher means edges concentrate inside communities
    more than a degree-preserving random graph would predict.
    """
    weights = _undirected_weights(graph)
    degree = {n: sum(weights[n].values()) for n in weights}
    m2 = sum(degree.values())  # 2m
    if m2 == 0:
        return 0.0
    community_of = {node: label for label, members in partition.items() for node in members}
    q = 0.0
    for i in graph.node_names():
        for j in graph.node_names():
            if community_of.get(i) != community_of.get(j):
                continue
            a_ij = weights[i].get(j, 0.0)
            q += a_ij - (degree[i] * degree[j]) / m2
    return q / m2


def community_report(graph: MoneyGraph) -> dict:
    partition = communities(graph)
    return {
        "n_communities": len(partition),
        "modularity": round(modularity(graph, partition), 4),
        "communities": [
            {"label": label, "size": len(members), "members": members}
            for label, members in partition.items()
        ],
        "interpretation": (
            "Clusters of fictional disclosure activity. Community membership "
            "is a structural description, not evidence of coordination."
        ),
    }
