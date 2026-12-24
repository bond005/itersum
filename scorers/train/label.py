"""F1: разметка Бернулли и ворота доли позитивных (F1-D1).

Метки — жёсткие 0/1 по сэмплам Бернулли от вероятностей учителя (§7.4.1:
spaCy TextCategorizer принимает только жёсткие метки). Все сэмплы
детерминированы фиксированным seed.
"""
from __future__ import annotations

import random

from itersum.exceptions import InvalidConfigError

_POSITIVE_SHARE_MIN = 0.20
_POSITIVE_SHARE_MAX = 0.80


def bernoulli_labels(probs: list[float], seed: int) -> list[int]:
    """Жёсткие метки `round(Bernoulli(p))` с фиксированным seed."""
    rng = random.Random(seed)
    labels: list[int] = []
    for prob in probs:
        if not 0.0 <= prob <= 1.0:
            raise InvalidConfigError(f"bernoulli_labels: probability {prob} outside [0, 1]")
        labels.append(1 if rng.random() < prob else 0)
    return labels


def positive_share(labels: list[int]) -> float:
    """Доля позитивных меток; для пустого вектора — 0.0."""
    if not labels:
        return 0.0
    return sum(labels) / len(labels)


def check_positive_share(
    share: float,
    low: float = _POSITIVE_SHARE_MIN,
    high: float = _POSITIVE_SHARE_MAX,
) -> None:
    """Ворота 20–80%: вне окна — InvalidConfigError (модель не обучается)."""
    if not low <= share <= high:
        raise InvalidConfigError(
            f"positive share {share:.1%} outside [{low:.0%}, {high:.0%}]; "
            "adjust the corpus mix and recheck before labeling"
        )


def readability_probability(score: float) -> float:
    """EN-учитель DeBERTa: шкала 1–20 инвертирована → P(positive) = (20 − s) / 19."""
    if not 1.0 <= score <= 20.0:
        raise InvalidConfigError(f"readability score {score} outside [1, 20]")
    return (20.0 - score) / 19.0
