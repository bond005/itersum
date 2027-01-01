"""H10-D5b: простые контрольные меры — длины, Жаккар, TF-IDF (веха 3).

Отношение более короткой стороны к более длинной; Жаккар множеств слов по
``\\w+`` в casefold; TF-IDF-косинус через sklearn ``TfidfVectorizer``
(lowercase, ``token_pattern=r"\\w+"``, униграммы, ``smooth_idf=True``,
``norm="l2"``) со словарём, обученным на уникальных текстах development
языка (для C вызывающий добавляет заголовки и лиды). Отбор по типу правки
или меткам выборки запрещён — меры считаются только по текстам. Неопределённые
значения — None с причиной в ``grouped_means``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_WORD = re.compile(r"\w+")


def length_ratio(tokens_a: int, tokens_b: int) -> float | None:
    """Отношение более короткой стороны к более длинной (D5b.5).

    Неположительная длина — None (неопределено).
    """
    if tokens_a <= 0 or tokens_b <= 0:
        return None
    shorter = min(tokens_a, tokens_b)
    longer = max(tokens_a, tokens_b)
    return shorter / longer


def word_jaccard(text_a: str, text_b: str) -> float | None:
    """Жаккар множеств слов по ``\\w+`` в casefold (D5b.5).

    Обе стороны пустые — None; одна пустая — 0.0.
    """
    words_a = set(_WORD.findall(text_a.casefold()))
    words_b = set(_WORD.findall(text_b.casefold()))
    union = words_a | words_b
    if not union:
        return None
    return len(words_a & words_b) / len(union)


def tfidf_cosines(
    rows: Sequence[tuple[str, str]], dev_texts: Sequence[str]
) -> list[float | None]:
    """TF-IDF-косинусы пар текстов (D5b.5).

    Словарь обучается на уникальных текстах development (как требует D5b.5);
    параметры: lowercase, ``\\w+``, униграммы, ``smooth_idf=True``, L2.
    Нулевой вектор стороны или пустой словарь — None (неопределено);
    несовпадающие тексты дают 0.0, а не None. sklearn загружается лениво —
    ошибка называет extra ``itersum[h10]``.
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise ImportError(
            "TF-IDF controls require the itersum[h10] extra: "
            "pip install 'itersum[h10]'"
        ) from exc
    unique_dev = sorted(set(dev_texts))
    if not unique_dev:
        return [None] * len(rows)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"\w+",
        ngram_range=(1, 1),
        smooth_idf=True,
        norm="l2",
    )
    vectorizer.fit(unique_dev)
    if not vectorizer.vocabulary_:
        return [None] * len(rows)
    left = vectorizer.transform([row[0] for row in rows])
    right = vectorizer.transform([row[1] for row in rows])
    values: list[float | None] = []
    for index, _ in enumerate(rows):
        left_norm = float(left[index].multiply(left[index]).sum())
        right_norm = float(right[index].multiply(right[index]).sum())
        if left_norm <= 0.0 or right_norm <= 0.0:
            values.append(None)
            continue
        dot = float(left[index].multiply(right[index]).sum())
        values.append(dot)
    return values


def grouped_means(
    values: Sequence[float], groups: Sequence[str]
) -> dict[str, tuple[float | None, str | None]]:
    """Средние по группам; нулевая дисперсия или < 2 значений — None с причиной.

    D5b.5: нулевая дисперсия и менее двух групп дают ``undefined`` с причиной;
    причина возвращается рядом со значением, а не молча подставляется ноль.
    """
    if len(values) != len(groups):
        raise ValueError("length mismatch")
    by_group: dict[str, list[float]] = {}
    for value, group in zip(values, groups, strict=True):
        by_group.setdefault(group, []).append(float(value))
    result: dict[str, tuple[float | None, str | None]] = {}
    for group in sorted(by_group):
        entries = by_group[group]
        if len(entries) < 2:
            result[group] = (None, "fewer_than_two")
            continue
        if all(entry == entries[0] for entry in entries):
            result[group] = (None, "zero_variance")
            continue
        result[group] = (sum(entries) / len(entries), None)
    return result
