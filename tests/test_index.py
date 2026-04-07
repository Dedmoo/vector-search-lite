import pytest

from vector_search_lite import VectorIndex
from vector_search_lite.index import cosine_similarity


def build_index() -> VectorIndex:
    idx = VectorIndex()
    idx.add("d1", "Python is a popular programming language for data science")
    idx.add("d2", "The Mediterranean diet includes olive oil and vegetables")
    idx.add("d3", "Machine learning models are trained on large datasets")
    idx.add("d4", "Football is a sport played by two teams of eleven players")
    return idx


def test_relevant_document_ranks_first():
    idx = build_index()
    hits = idx.search("training machine learning datasets", k=3)
    assert hits[0].doc_id == "d3"
    assert hits[0].score > 0


def test_k_limits_results():
    idx = build_index()
    hits = idx.search("python machine learning data", k=2)
    assert len(hits) == 2
    assert all(h.score > 0 for h in hits)


def test_zero_score_hits_are_filtered():
    idx = build_index()
    assert idx.search("zzzznonexistenttoken", k=5) == []


def test_empty_index_returns_empty():
    assert VectorIndex().search("anything") == []


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        build_index().search("x", k=0)


def test_add_validation():
    idx = VectorIndex()
    with pytest.raises(ValueError):
        idx.add("", "text")
    with pytest.raises(ValueError):
        idx.add("id", "   ")


def test_cosine_bounds():
    a = {"x": 1.0, "y": 1.0}
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, {"z": 1.0}) == 0.0
    assert cosine_similarity(a, {}) == 0.0


def test_reindex_after_add():
    idx = VectorIndex()
    idx.add("a", "alpha beta gamma")
    first = idx.search("alpha", k=1)
    assert first[0].doc_id == "a"
    idx.add("b", "alpha alpha alpha")
    hits = idx.search("alpha", k=2)
    assert len(hits) == 2


def test_remove_and_contains():
    idx = VectorIndex()
    idx.add("a", "alpha beta")
    assert idx.contains("a")
    assert idx.remove("a") is True
    assert not idx.contains("a")
    assert idx.remove("missing") is False
    assert len(idx) == 0
