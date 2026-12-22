"""Document clustering from scratch: deterministic spherical k-means
over TF-IDF embeddings, plus cluster purity against labelled topics.

Spherical k-means = k-means where assignment and centroids use cosine
geometry, the right geometry for L2-normalised text vectors.  Seeding
is farthest-point (deterministic k-means++ without the randomness), so
repeated runs are bit-identical.  This is the unsupervised NLP half of
the project: do filing texts cluster into the labelled topics
(energy / transport / technology / health / labour) without ever
being shown the labels?
"""

from __future__ import annotations

import math
from collections import Counter

from .tfidf import TfidfIndex


def _normalise(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0:
        return {}
    return {t: v / norm for t, v in sorted(vec.items())}


def _centroid(vectors: list[dict[str, float]]) -> dict[str, float]:
    total: Counter[str] = Counter()
    for vec in vectors:
        total.update(vec)
    return _normalise(dict(total))


def spherical_kmeans(index: TfidfIndex, k: int = 5,
                     max_iter: int = 100) -> dict[str, int]:
    """Return doc_id -> cluster index. Deterministic farthest-point seed."""
    doc_ids = sorted(index.doc_ids)
    if k >= len(doc_ids):
        return {doc_id: i for i, doc_id in enumerate(doc_ids)}
    # Farthest-point seeding: first seed is the lexicographically first
    # doc; each next seed maximises min cosine-distance to chosen seeds.
    seeds = [doc_ids[0]]
    while len(seeds) < k:
        best_doc, best_dist = None, -1.0
        for doc_id in doc_ids:
            if doc_id in seeds:
                continue
            dist = min(
                1.0 - TfidfIndex.cosine(index.vectors[doc_id], index.vectors[s])
                for s in seeds
            )
            if dist > best_dist:
                best_doc, best_dist = doc_id, dist
        seeds.append(best_doc)  # type: ignore[arg-type]
    centroids = [dict(index.vectors[s]) for s in seeds]
    assignments: dict[str, int] = {}
    for _ in range(max_iter):
        new_assignments: dict[str, int] = {}
        for doc_id in doc_ids:
            sims = [TfidfIndex.cosine(index.vectors[doc_id], c) for c in centroids]
            new_assignments[doc_id] = max(range(k), key=lambda i: (sims[i], -i))
        if new_assignments == assignments:
            break
        assignments = new_assignments
        for cluster in range(k):
            members = [index.vectors[d] for d in doc_ids if assignments[d] == cluster]
            if members:
                centroids[cluster] = _centroid(members)
    return assignments


def cluster_report(index: TfidfIndex, labels: dict[str, str],
                   k: int = 5) -> dict:
    """Cluster, then grade against ground-truth topic labels (purity)."""
    assignments = spherical_kmeans(index, k=k)
    clusters: dict[int, list[str]] = {}
    for doc_id, cluster in assignments.items():
        clusters.setdefault(cluster, []).append(doc_id)
    rows = []
    correct = 0
    for cluster in sorted(clusters):
        members = sorted(clusters[cluster])
        label_counts = Counter(labels[d] for d in members if d in labels)
        majority, majority_n = label_counts.most_common(1)[0]
        correct += majority_n
        centroid = _centroid([index.vectors[d] for d in members])
        top_terms = [t for t, _ in sorted(centroid.items(),
                                          key=lambda kv: (-kv[1], kv[0]))[:6]]
        rows.append({
            "cluster": cluster,
            "size": len(members),
            "majority_topic": majority,
            "majority_share": round(majority_n / len(members), 4),
            "top_terms": top_terms,
            "label_counts": dict(sorted(label_counts.items())),
        })
    total = sum(len(v) for v in clusters.values())
    return {
        "k": k,
        "n_documents": total,
        "purity": round(correct / total, 4) if total else 0.0,
        "clusters": rows,
    }
