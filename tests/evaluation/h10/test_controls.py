"""H10-D5b веха 3: простые контрольные меры (длины, Жаккар, TF-IDF).

D5b.5: отношение более короткой стороны к более длинной, Жаккар множеств
слов по ``\\w+`` в casefold и TF-IDF-косинус через sklearn
``TfidfVectorizer`` (lowercase, ``\\w+``, униграммы, ``smooth_idf=True``,
L2) со словарём, обученным на уникальных текстах development языка (для C
вызывающий добавляет заголовки и лиды). Отбор по типу правки или меткам
выборки запрещён. Неопределённые значения — None с причиной.
"""

from __future__ import annotations

import math

import pytest

from itersum.evaluation.h10.controls import (
    grouped_means,
    length_ratio,
    tfidf_cosines,
    word_jaccard,
)


class TestLengthRatio:
    def test_shorter_to_longer(self):
        assert length_ratio(100, 200) == pytest.approx(0.5)

    def test_order_free(self):
        assert length_ratio(200, 100) == pytest.approx(0.5)
        assert length_ratio(7, 7) == pytest.approx(1.0)

    def test_non_positive_undefined(self):
        assert length_ratio(0, 10) is None
        assert length_ratio(10, -1) is None
        assert length_ratio(0, 0) is None


class TestWordJaccard:
    def test_known(self):
        assert word_jaccard("the cat sat", "the cat ran") == pytest.approx(0.5)

    def test_casefold_and_word_pattern(self):
        assert word_jaccard("The Cat!", "the cat.") == pytest.approx(1.0)

    def test_disjoint(self):
        assert word_jaccard("alpha", "beta") == pytest.approx(0.0)

    def test_one_empty(self):
        assert word_jaccard("alpha", " ") == pytest.approx(0.0)

    def test_both_empty_undefined(self):
        assert word_jaccard("", "  ") is None


class TestTfidf:
    def test_identical_and_disjoint(self):
        values = tfidf_cosines(
            [("the cat", "the cat"), ("the cat", "a dog")],
            ["the cat sat", "a dog runs"],
        )
        assert values[0] == pytest.approx(1.0)
        assert values[1] == pytest.approx(0.0)

    def test_vocabulary_from_development_only(self):
        # «gamma» нет в словаре development — игнорируется при подсчёте.
        values = tfidf_cosines(
            [("alpha gamma", "alpha beta")],
            ["alpha beta"],
        )
        assert values[0] == pytest.approx(2.0**-0.5)

    def test_symmetry(self):
        values = tfidf_cosines(
            [("one two", "one three"), ("one three", "one two")],
            ["one two three"],
        )
        assert values[0] == pytest.approx(values[1])

    def test_zero_vector_undefined(self):
        values = tfidf_cosines([("", "the cat")], ["the cat sat"])
        assert values[0] is None

    def test_empty_development_all_undefined(self):
        values = tfidf_cosines([("a", "b")], [])
        assert values == [None]

    def test_missing_sklearn_names_extra(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "sklearn.feature_extraction.text":
                raise ImportError("no sklearn")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError, match=r"itersum\[h10\]"):
            tfidf_cosines([("a", "b")], ["a b"])


class TestGroupedMeans:
    def test_means(self):
        result = grouped_means([1.0, 2.0, 3.0, 4.0], ["a", "a", "b", "b"])
        assert result["a"] == (pytest.approx(1.5), None)
        assert result["b"] == (pytest.approx(3.5), None)

    def test_zero_variance_undefined(self):
        result = grouped_means([5.0, 5.0], ["a", "a"])
        value, reason = result["a"]
        assert value is None
        assert reason == "zero_variance"

    def test_fewer_than_two_undefined(self):
        result = grouped_means([7.0], ["a"])
        value, reason = result["a"]
        assert value is None
        assert reason == "fewer_than_two"

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            grouped_means([1.0], ["a", "b"])
