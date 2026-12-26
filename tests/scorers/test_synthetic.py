"""F1 tests: synthetic tail perturbations (F1-D1, corpus source (c))."""

from __future__ import annotations

import random

import pytest
from train.synthetic import (
    agreement_breaks,
    agreement_controls,
    clean_shorts,
    giant_sentences,
    short_breaks,
    short_controls,
    short_pairs,
    synthetic_batch,
    word_salads,
)

from itersum.exceptions import InvalidConfigError

SENTENCES = [
    "Студент читает интересную книгу вечером после занятий",
    "Девочка рисует красивую картину у окна",
    "Врач выписал нужное лекарство пациенту",
    "Птицы весело поют в саду на рассвете",
]


def test_agreement_templates_pairwise() -> None:
    controls = agreement_controls("ru")
    breaks = agreement_breaks("ru")
    assert len(controls) == len(breaks) == 10
    assert all(control != broken for control, broken in zip(controls, breaks, strict=True))
    assert agreement_breaks("en")[0] == "The student read an interesting book"


def test_agreement_unknown_language() -> None:
    with pytest.raises(InvalidConfigError, match="language"):
        agreement_breaks("de")


def test_word_salad_deterministic_and_different() -> None:
    first = word_salads(SENTENCES, random.Random(42), count=2)
    second = word_salads(SENTENCES, random.Random(42), count=2)
    assert first == second  # детерминизм
    for salad, source in zip(first, SENTENCES, strict=False):
        assert salad != source
        assert sorted(salad.split()) == sorted(source.split())


def test_word_salad_skips_short_sentences() -> None:
    assert word_salads(["Одно слово", "Ещё"], random.Random(1), count=5) == []


def test_giant_sentences_concatenate_without_full_stops() -> None:
    giants = giant_sentences(SENTENCES, random.Random(7), count=1, chunk=4)
    assert len(giants) == 1
    assert ". " not in giants[0]  # склейка без внутренних точек
    assert giants[0].endswith(".")


def test_clean_shorts_filter() -> None:
    shorts = clean_shorts(
        ["Короткое предложение тут", "Очень длинное предложение " * 5],
        random.Random(1),
        count=5,
    )
    assert shorts == ["Короткое предложение тут"]


def test_short_controls_deterministic_bounded_unique() -> None:
    for language in ("ru", "en"):
        first = short_controls(language, random.Random(42), 500)
        second = short_controls(language, random.Random(42), 500)
        assert first == second  # детерминизм при том же rng
        assert len(first) == 500
        assert len(set(first)) == 500  # без дублей
        for sentence in first:
            assert sentence.endswith(".")
            assert 3 <= len(sentence.split()) <= 8
            assert sentence[0].isupper()


def test_short_controls_edges() -> None:
    assert short_controls("en", random.Random(0), 0) == []
    with pytest.raises(InvalidConfigError, match="unknown language"):
        short_controls("fr", random.Random(0), 10)
    with pytest.raises(InvalidConfigError, match="count"):
        short_controls("en", random.Random(0), -1)


def test_short_pairs_minimal_and_balanced() -> None:
    for language in ("ru", "en"):
        pairs = short_pairs(language, random.Random(7), 300)
        assert len(pairs) == 300
        for good, broken in pairs:
            assert good != broken
            # минимальность: ровно одно слово отличается
            good_words, broken_words = good.split(), broken.split()
            assert len(good_words) == len(broken_words)
            differing = [
                (g, b) for g, b in zip(good_words, broken_words, strict=True) if g != b
            ]
            assert len(differing) == 1
            assert good.endswith(".") and broken.endswith(".")
            assert 3 <= len(good.split()) <= 8
    # половинки пар согласованы: controls и breaks из одного rng — пары
    good = short_controls("en", random.Random(11), 50)
    bad = short_breaks("en", random.Random(11), 50)
    pairs = short_pairs("en", random.Random(11), 50)
    assert good == [p[0] for p in pairs]
    assert bad == [p[1] for p in pairs]


def test_short_pairs_deterministic_and_edges() -> None:
    first = short_pairs("ru", random.Random(3), 100)
    second = short_pairs("ru", random.Random(3), 100)
    assert first == second
    assert short_pairs("en", random.Random(0), 0) == []
    with pytest.raises(InvalidConfigError, match="count"):
        short_pairs("en", random.Random(0), -1)


def test_synthetic_batch_routing_and_determinism() -> None:
    batch = synthetic_batch("word_salads", "ru", SENTENCES, seed=5, count=2)
    again = synthetic_batch("word_salads", "ru", SENTENCES, seed=5, count=2)
    assert batch == again
    assert len(synthetic_batch("agreement_breaks", "ru", [], seed=1, count=3)) == 3
    assert len(synthetic_batch("agreement_controls", "ru", [], seed=1, count=2)) == 2
    with pytest.raises(InvalidConfigError, match="unknown kind"):
        synthetic_batch("bogus", "ru", [], seed=1, count=1)
