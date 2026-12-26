"""F1-D6 tests: length-balancing of labeled rows."""

from __future__ import annotations

import pytest
from train.balance import LENGTH_BINS, MIN_BIN_SIZE, balance_rows, bin_of, words_of

from itersum.exceptions import InvalidConfigError


def make_rows(spec: list[tuple[int, int]]) -> list[dict]:
    """Строки: (длина в словах, метка). Тексты различимы (w{i} w w w ...)."""
    rows = []
    for index, (words, label) in enumerate(spec):
        text = f"w{index} " + " ".join(["w"] * (words - 1))
        rows.append({"text": text, "label": label})
    return rows


def test_words_and_bin_mapping() -> None:
    assert words_of("раз два три") == 3
    assert bin_of(3) == 0
    assert bin_of(60) == len(LENGTH_BINS) - 1
    assert bin_of(61) is None
    assert bin_of(2) is None


def test_cap_drops_long_rows() -> None:
    rows = make_rows([(3, 1)] * 30 + [(80, 0)] * 5 + [(3, 0)] * 10)
    kept, report = balance_rows(rows)
    assert report["capped_rows"] == 5
    assert all(words_of(r["text"]) <= 60 for r in kept)


def test_trims_majority_to_band() -> None:
    # Бин 3–4: 80+/20− (0.8); бин 10–14: 100+/100− (0.5).
    # Глобальная доля 0.6 → полоса [0.55, 0.65]: оба бина триммятся.
    rows = make_rows([(3, 1)] * 80 + [(3, 0)] * 20 + [(10, 1)] * 100 + [(10, 0)] * 100)
    kept, report = balance_rows(rows)
    positives = sum(1 for r in kept if r["label"] == 1)
    negatives = sum(1 for r in kept if r["label"] == 0)
    share = positives / (positives + negatives)
    assert 0.55 - 1e-9 <= share <= 0.65 + 1e-9
    for entry in report["last_pass"]["bins"].values():
        after = entry["share_after"]
        if after is not None:
            assert 0.55 - 1e-9 <= after <= 0.65 + 1e-9


def test_keeps_prefix_of_majority_class() -> None:
    # Из 80 позитивных бина 3–4 остаются первые по порядку.
    rows = make_rows([(3, 1)] * 80 + [(3, 0)] * 20 + [(10, 1)] * 100 + [(10, 0)] * 100)
    kept, _ = balance_rows(rows)
    kept_positive_texts = [
        r["text"] for r in kept if r["label"] == 1 and words_of(r["text"]) == 3
    ]
    original_positive_texts = [
        r["text"] for r in rows if r["label"] == 1 and words_of(r["text"]) == 3
    ]
    assert kept_positive_texts == original_positive_texts[: len(kept_positive_texts)]


def test_tiny_bin_dropped_others_kept() -> None:
    # Бин 3–4 (4 строки) меньше MIN_BIN_SIZE → выброшен; бин 10–14 выравнивается
    # к глобальной доле (0.516) триммингом негативов.
    rows = make_rows([(3, 1)] * 3 + [(3, 0)] * 1 + [(10, 0)] * 30 + [(10, 1)] * 30)
    kept, report = balance_rows(rows)
    assert len(kept) == 58
    assert all(words_of(r["text"]) >= 10 for r in kept)
    dropped = [
        bin_name for bin_name, entry in report["last_pass"]["bins"].items() if entry.get("dropped")
    ]
    assert "(3, 4)" in dropped


def test_single_class_bin_dropped() -> None:
    # Одноклассовый бин невозможно привести к доле — выбрасывается целиком;
    # второй бин сбалансирован и остаётся как есть.
    rows = make_rows([(3, 1)] * 30 + [(10, 1)] * 30 + [(10, 0)] * 30)
    kept, report = balance_rows(rows)
    assert all(words_of(r["text"]) == 10 for r in kept)
    dropped = [
        bin_name for bin_name, entry in report["last_pass"]["bins"].items() if entry.get("dropped")
    ]
    assert "(3, 4)" in dropped
    positives = sum(1 for r in kept if r["label"] == 1)
    # бин выравнен к исходной глобальной доле (2/3), а не к 50/50
    assert len(kept) == 45
    assert abs(positives / len(kept) - 2 / 3) < 1e-9


def test_deterministic_and_validation() -> None:
    rows = make_rows([(3, 1)] * 30 + [(3, 0)] * 10 + [(10, 0)] * 30 + [(10, 1)] * 30)
    first, _ = balance_rows(rows)
    second, _ = balance_rows(rows)
    assert first == second
    with pytest.raises(InvalidConfigError, match="margin"):
        balance_rows(rows, margin=0.7)
    with pytest.raises(InvalidConfigError, match="label"):
        balance_rows([{"text": "w w w", "label": 2}])
    with pytest.raises(InvalidConfigError, match="max_words"):
        balance_rows(rows, max_words=0)
    with pytest.raises(InvalidConfigError, match="protected"):
        balance_rows(rows, protected=[True] * (len(rows) - 1))


def test_protected_rows_survive() -> None:
    # F1-D7: защищённые строки не триммятся по бинам и все сохраняются.
    rows = make_rows([(3, 1)] * 20 + [(3, 0)] * 10 + [(10, 1)] * 10 + [(10, 0)] * 20)
    protected = [False] * len(rows)
    for index, row in enumerate(rows):
        if words_of(row["text"]) == 3 and row["label"] == 0:
            protected[index] = True
        if words_of(row["text"]) == 10 and row["label"] == 1:
            protected[index] = True
    kept, report = balance_rows(rows, protected=protected)
    protected_texts = {row["text"] for row, flag in zip(rows, protected, strict=True) if flag}
    kept_texts = {row["text"] for row in kept}
    assert protected_texts <= kept_texts
    assert report["protected_rows"] == sum(protected)


def test_min_bin_size_constant() -> None:
    # Порог мелких бинов: константа участвует в решении о выбросе.
    assert MIN_BIN_SIZE == 20
