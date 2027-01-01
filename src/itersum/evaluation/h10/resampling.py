"""H10-D5b: ресемплинг целых групп и интервалы Бонферрони (веха 3).

Розыгрыши — ``numpy.random.default_rng(42)``, с возвращением наблюдаемого
числа групп; все строки группы и кратности сохраняются, парные разности
обязаны использовать одинаковые розыгрыши индексов (вызывающий берёт их из
``draw_indices``). Подтверждающие интервалы H1/H2 — процентили 0.625/99.375
(``linear``, семейная ошибка 0.05 на четыре сравнения), прочие —
исследовательские 2.5/97.5. Более 1% неопределённых реплик делает
подтверждающие интервалы недействительными (``undefined_share``).
Частоты выбора на development — 2 000 кластерных розыгрышей. Одна компонента
интервала не даёт. Полная точность сохраняется до вывода.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

CONFIRMATORY_PERCENTILES = (0.625, 99.375)
EXPLORATORY_PERCENTILES = (2.5, 97.5)
DEFAULT_DRAWS = 10_000
DEFAULT_SELECTION_DRAWS = 2_000
SEED = 42


def draw_indices(
    n_groups: int,
    n_draws: int = DEFAULT_DRAWS,
    rng: np.random.Generator | None = None,
) -> np.ndarray[Any, Any]:
    """Индексы групповых розыгрышей ``(n_draws, n_groups)`` (D5b.6).

    Каждый розыгрыш — ``n_groups`` индексов с возвращением из наблюдаемых
    групп; парные разности обязаны использовать один и тот же массив.
    Одна компонента интервала не даёт — ValueError.
    """
    if n_groups < 2:
        raise ValueError("one component gives no interval (H10-D5b)")
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    generator = rng if rng is not None else np.random.default_rng(SEED)
    return generator.integers(0, n_groups, size=(n_draws, n_groups))


def interval(values: Sequence[float], *, confirmatory: bool) -> tuple[float, float]:
    """Процентильный интервал реплик (D5b.6), неконечные значения игнорируются.

    ``confirmatory=True`` — процентили 0.625/99.375 (Бонферрони на семейство
    H1/H2 из четырёх сравнений), иначе исследовательские 2.5/97.5.
    Интерполяция ``linear``; пустой набор конечных значений — ValueError.
    """
    finite = np.asarray(
        [value for value in values if np.isfinite(value)], dtype=np.float64
    )
    if finite.size == 0:
        raise ValueError("no finite replicates for the interval (H10-D5b)")
    lower_pct, upper_pct = (
        CONFIRMATORY_PERCENTILES if confirmatory else EXPLORATORY_PERCENTILES
    )
    lower = float(np.percentile(finite, lower_pct, method="linear"))
    upper = float(np.percentile(finite, upper_pct, method="linear"))
    return lower, upper


def undefined_share(values: Sequence[float]) -> float:
    """Доля неопределённых (неконечных) реплик; > 1% — интервал недействителен."""
    if not values:
        return 0.0
    nonfinite = sum(1 for value in values if not np.isfinite(value))
    return nonfinite / len(values)


def selection_frequencies(
    observed_groups: Sequence[str],
    select: Callable[[list[str]], tuple[str, int] | None],
    n_draws: int = DEFAULT_SELECTION_DRAWS,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Частоты семейств и слоёв победителя на кластерных розыгрышах (D5b.6).

    ``select`` получает список ID групп розыгрыша (с кратностями) и возвращает
    ``(семейство, слой)`` победителя или None для неопределённого розыгрыша.
    Повторный выбор на test запрещён — вызывающий строит матрицу только из
    development. Полная точность: возвращаются сырые счётчики.
    """
    if len(observed_groups) < 2:
        raise ValueError("selection frequencies need at least two groups (H10-D5b)")
    generator = rng if rng is not None else np.random.default_rng(SEED)
    family_counts: Counter[str] = Counter()
    layer_counts: Counter[int] = Counter()
    undefined = 0
    size = len(observed_groups)
    for _ in range(n_draws):
        drawn = [observed_groups[int(index)] for index in generator.integers(0, size, size=size)]
        outcome = select(drawn)
        if outcome is None:
            undefined += 1
            continue
        family_counts[outcome[0]] += 1
        layer_counts[outcome[1]] += 1
    return {
        "draws": n_draws,
        "undefined": undefined,
        "family": dict(sorted(family_counts.items())),
        "layer": {str(layer): count for layer, count in sorted(layer_counts.items())},
    }
