"""A tiny, dependency-free vector search engine (TF-IDF + cosine similarity)."""
from .tfidf import TfidfVectorizer
from .index import VectorIndex, SearchHit

__all__ = ["TfidfVectorizer", "VectorIndex", "SearchHit"]
__version__ = "0.1.0"
