"""Minimal TF-IDF vectorizer implemented with the standard library only."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class TfidfVectorizer:
    """Fit a vocabulary and inverse-document-frequency table, then transform.

    Vectors are returned as sparse dicts mapping term -> tf-idf weight.
    """

    def __init__(self) -> None:
        self.vocabulary_: dict[str, int] = {}
        self.idf_: dict[str, float] = {}
        self._fitted = False

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        if not documents:
            raise ValueError("Cannot fit on an empty corpus.")

        df: Counter[str] = Counter()
        for doc in documents:
            for term in set(tokenize(doc)):
                df[term] += 1

        n = len(documents)
        self.vocabulary_ = {term: i for i, term in enumerate(sorted(df))}
        # Smoothed idf keeps weights positive and stable.
        self.idf_ = {term: math.log((1 + n) / (1 + freq)) + 1.0 for term, freq in df.items()}
        self._fitted = True
        return self

    def transform(self, text: str) -> dict[str, float]:
        if not self._fitted:
            raise RuntimeError("Vectorizer must be fitted before transform().")

        counts = Counter(tokenize(text))
        if not counts:
            return {}
        total = sum(counts.values())

        vector: dict[str, float] = {}
        for term, count in counts.items():
            idf = self.idf_.get(term)
            if idf is None:
                continue  # unseen term
            vector[term] = (count / total) * idf
        return vector

    def fit_transform(self, documents: list[str]) -> list[dict[str, float]]:
        self.fit(documents)
        return [self.transform(doc) for doc in documents]
