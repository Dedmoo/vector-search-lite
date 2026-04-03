import pytest

from vector_search_lite import TfidfVectorizer


def test_fit_builds_vocabulary():
    v = TfidfVectorizer()
    v.fit(["the cat sat", "the dog ran"])
    assert "cat" in v.vocabulary_
    assert "dog" in v.vocabulary_


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        TfidfVectorizer().transform("hello")


def test_fit_empty_raises():
    with pytest.raises(ValueError):
        TfidfVectorizer().fit([])


def test_unseen_terms_ignored():
    v = TfidfVectorizer()
    v.fit(["alpha beta"])
    vec = v.transform("alpha zzzz")
    assert "alpha" in vec
    assert "zzzz" not in vec


def test_common_term_has_lower_idf_than_rare():
    v = TfidfVectorizer()
    v.fit(["common word", "common thing", "common idea", "rare"])
    assert v.idf_["common"] < v.idf_["rare"]
