"""TF-IDF embeddings and cosine retrieval, from scratch (NLP core).

This is the NLP & LLMs layer made inspectable: filing text becomes a
sparse TF-IDF vector (a classical embedding), queries are embedded the
same way, and retrieval is exact cosine similarity with filing-id
citations.  In an LLM system this is the retrieval half of RAG -- the
part that decides what evidence the model is allowed to see.  Keeping
it deterministic and dependency-free means every retrieved document can
be explained term by term, which a black-box embedding cannot.

Features implemented from first principles:
* tokenisation + stopword removal + light suffix stemming
* sublinear term frequency (1 + log tf)
* smoothed inverse document frequency
* L2-normalised sparse vectors, cosine similarity, top-k retrieval
* per-term contribution explanation for any (query, document) match
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on",
    "related", "reports", "report", "fictional", "disclosure",
    "recipient", "amount", "reported", "period", "subject", "matter",
    "is", "are", "was", "were", "by", "with", "from", "that", "this",
    "as", "at", "be", "it", "its",
}

_TOKEN = re.compile(r"[a-z][a-z0-9]+")


def stem(token: str) -> str:
    """Very light suffix stemmer (plural / -ing / -ed), deterministic."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + repl
    return token


def tokenize(text: str) -> list[str]:
    return [
        stem(tok) for tok in _TOKEN.findall(text.lower())
        if tok not in STOPWORDS and len(tok) > 2
    ]


class TfidfIndex:
    """Sparse TF-IDF index over a fixed corpus of (doc_id, text)."""

    def __init__(self, documents: list[tuple[str, str]]) -> None:
        self.doc_ids = [doc_id for doc_id, _ in documents]
        self.texts = dict(documents)
        tokenised = {doc_id: tokenize(text) for doc_id, text in documents}
        n_docs = len(documents)
        doc_freq: Counter[str] = Counter()
        for tokens in tokenised.values():
            doc_freq.update(set(tokens))
        self.idf: dict[str, float] = {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in sorted(doc_freq.items())
        }
        self.vectors: dict[str, dict[str, float]] = {
            doc_id: self._vectorise(tokens) for doc_id, tokens in tokenised.items()
        }
        # Inverted index for explanation / candidate generation.
        self.postings: dict[str, list[str]] = defaultdict(list)
        for doc_id, vec in self.vectors.items():
            for term in vec:
                self.postings[term].append(doc_id)

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items() if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {term: v / norm for term, v in sorted(vec.items())}

    def embed_query(self, query: str) -> dict[str, float]:
        return self._vectorise(tokenize(query))

    @staticmethod
    def cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
        return sum(v * larger.get(term, 0.0) for term, v in smaller.items())

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Top-k documents by cosine similarity, with term explanations."""
        q_vec = self.embed_query(query)
        scored = []
        for doc_id in self.doc_ids:
            score = self.cosine(q_vec, self.vectors[doc_id])
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        results = []
        for doc_id, score in scored[:k]:
            contributions = sorted(
                (
                    (term, q_vec[term] * self.vectors[doc_id][term])
                    for term in q_vec.keys() & self.vectors[doc_id].keys()
                ),
                key=lambda kv: (-kv[1], kv[0]),
            )
            results.append({
                "doc_id": doc_id,
                "score": round(score, 4),
                "top_terms": [term for term, _ in contributions[:5]],
                "citation": f"[{doc_id}]",
            })
        return results

    def top_terms(self, doc_id: str, k: int = 8) -> list[str]:
        vec = self.vectors.get(doc_id, {})
        return [t for t, _ in sorted(vec.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    @property
    def vocabulary_size(self) -> int:
        return len(self.idf)
