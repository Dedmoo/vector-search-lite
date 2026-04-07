"""In-memory nearest-neighbour index using cosine similarity over TF-IDF."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .tfidf import TfidfVectorizer


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    score: float
    text: str


def cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    # Iterate over the smaller vector for the dot product.
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(weight * large.get(term, 0.0) for term, weight in small.items())
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorIndex:
    """Add documents, then run cosine similarity search.

    The index (re)fits the vectorizer whenever documents change, which keeps the
    idf table consistent for a small in-memory corpus.
    """

    def __init__(self) -> None:
        self._docs: dict[str, str] = {}
        self._vectorizer = TfidfVectorizer()
        self._vectors: dict[str, dict[str, float]] = {}
        self._dirty = False

    def add(self, doc_id: str, text: str) -> None:
        if not doc_id:
            raise ValueError("doc_id is required.")
        if not text or not text.strip():
            raise ValueError("text is required.")
        self._docs[doc_id] = text
        self._dirty = True

    def remove(self, doc_id: str) -> bool:
        """Remove a document. Returns True if it existed."""
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        self._dirty = True
        return True

    def contains(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def __len__(self) -> int:
        return len(self._docs)

    def _reindex(self) -> None:
        if not self._docs:
            self._vectors = {}
            self._dirty = False
            return
        self._vectorizer.fit(list(self._docs.values()))
        self._vectors = {
            doc_id: self._vectorizer.transform(text) for doc_id, text in self._docs.items()
        }
        self._dirty = False

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if k <= 0:
            raise ValueError("k must be positive.")
        if not self._docs:
            return []
        if self._dirty:
            self._reindex()

        query_vec = self._vectorizer.transform(query)
        hits = [
            SearchHit(doc_id, cosine_similarity(query_vec, vec), self._docs[doc_id])
            for doc_id, vec in self._vectors.items()
        ]
        hits = [h for h in hits if h.score > 0]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
