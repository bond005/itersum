"""E9-D3/D4: population selection, paired deltas and reporting statistics.

Чистые функции над записями парного сравнения: выборка R > 1 (до генерации),
разности метрик по ID, доли побед, бутстрэп-интервалы среднего с учётом
зависимых строк одного источника и доля выбраковки без подстановки нуля.
Без I/O и без моделей — вся матрица E9 проверяется офлайн.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from itersum.evaluation.paired import BASELINE_METHOD, ITERSUM_METHOD, PairedRow

# Границы категорий по R = source_tokens / usable_tokens (E9-D3).
RATIO_GROUPS = (
    (1.0, "short"),
    (2.0, "moderately-long"),
    (4.0, "long"),
    (16.0, "very-long"),
    (float("inf"), "extremely-long"),
)


def ratio_group(ratio: float) -> str:
    """Категория длины по R: (1,2], (2,4], (4,16], >16; R <= 1 — short."""
    for bound, name in RATIO_GROUPS:
        if ratio <= bound:
            return name
    raise AssertionError("unreachable: inf bound")  # pragma: no cover


def select_primary_population(rows: Sequence[PairedRow]) -> list[str]:
    """ID основной выборки E9-D3: полные пары с R > 1.

    Для каждого ID требуются ровно две записи (по одной на метод) без ошибок
    и с известными длинами; выборка определяется ПОРЯДКОМ длин, а не
    результатами генерации. Ошибки валидации перечисляют ID.
    """
    by_id: dict[str, dict[str, PairedRow]] = defaultdict(dict)
    for row in rows:
        if row.id in by_id[row.id] and row.method in by_id[row.id]:
            raise ValueError(f"duplicate row for id {row.id!r}, method {row.method!r} (E9-D4)")
        by_id[row.id][row.method] = row
    selected: list[str] = []
    for id_, arms in sorted(by_id.items()):
        baseline = arms.get(BASELINE_METHOD)
        itersum = arms.get(ITERSUM_METHOD)
        if baseline is None or itersum is None:
            raise ValueError(f"incomplete pair for id {id_!r} (E9-D4)")
        if baseline.error is not None or itersum.error is not None:
            continue
        if baseline.source_tokens <= 0 or baseline.usable_tokens <= 0:
            raise ValueError(f"missing lengths for id {id_!r} (E9-D3)")
        if baseline.length_ratio > 1.0 or baseline.source_tokens > baseline.usable_tokens:
            selected.append(id_)
    return selected


def paired_deltas(
    ids: Sequence[str], metrics: Mapping[tuple[str, str], Mapping[str, float]]
) -> dict[str, dict[str, float]]:
    """Разности «itersum − baseline» по каждой метрике для заданных ID."""
    deltas: dict[str, dict[str, float]] = {}
    for id_ in ids:
        ours = metrics.get((id_, ITERSUM_METHOD))
        baseline = metrics.get((id_, BASELINE_METHOD))
        if ours is None or baseline is None:
            raise ValueError(f"missing metrics for id {id_!r} (E9-D4)")
        deltas[id_] = {name: ours[name] - baseline[name] for name in ours if name in baseline}
    return deltas


def rejection_share(rows: Sequence[PairedRow]) -> float | None:
    """Доля выбраковки по всем генерациям `itersum` (E9-D2).

    Складываются счётчики всех уровней и повторных генераций; нулевой
    знаменатель или неполные счётчики дают None — статус NOT-RUN, а не 0%.
    """
    rejected = 0
    accepted = 0
    complete = False
    for row in rows:
        if row.method != ITERSUM_METHOD or row.error is not None:
            continue
        if row.rejected_candidates is None or row.accepted_candidates is None:
            return None
        rejected += row.rejected_candidates
        accepted += row.accepted_candidates
        complete = True
    if not complete or rejected + accepted == 0:
        return None
    return rejected / (rejected + accepted)


@dataclass(frozen=True)
class GroupStatistics:
    """Сводные показатели одной метрики по набору пар (E9-D4)."""

    metric: str
    n_pairs: int
    mean_ours: float
    mean_baseline: float
    mean_delta: float
    median_delta: float
    std_delta: float
    wins: int
    ties: int
    losses: int
    ci_low: float | None = None
    ci_high: float | None = None


def group_statistics(
    ids: Sequence[str], metrics: Mapping[tuple[str, str], Mapping[str, float]], metric: str
) -> GroupStatistics:
    """Средние, медиана, разброс и доли побед по парам (E9-D4)."""
    deltas = paired_deltas(ids, metrics)
    ours = [metrics[(id_, ITERSUM_METHOD)][metric] for id_ in ids]
    baseline = [metrics[(id_, BASELINE_METHOD)][metric] for id_ in ids]
    values = [deltas[id_][metric] for id_ in ids]
    n = len(values)
    mean = sum(values) / n
    sorted_values = sorted(values)
    median = (
        sorted_values[n // 2]
        if n % 2 == 1
        else (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
    )
    variance = sum((value - mean) ** 2 for value in values) / n
    wins = sum(1 for value in values if value > 0)
    ties = sum(1 for value in values if value == 0)
    losses = n - wins - ties
    return GroupStatistics(
        metric=metric,
        n_pairs=n,
        mean_ours=sum(ours) / n,
        mean_baseline=sum(baseline) / n,
        mean_delta=mean,
        median_delta=median,
        std_delta=variance**0.5,
        wins=wins,
        ties=ties,
        losses=losses,
    )


def bootstrap_mean_ci(
    deltas: Mapping[str, Mapping[str, float]],
    metric: str,
    *,
    groups: Mapping[str, str] | None = None,
    n_replicates: int = 10_000,
    seed: int = 20261230,
    confidence: float = 0.95,
) -> tuple[float | None, float | None]:
    """Парный бутстрэп-интервал среднего (E9-D4).

    Ресэмплинг идёт по единицам источника: все зависимые пары одного текста
    (``groups``: ID → ключ источника; по умолчанию каждый ID сам себе ключ)
    выбираются вместе. Пустой вход или одна единица без вариации → (None, None)
    для среднего, совпадающего на всех репликах.
    """
    if not deltas:
        return None, None
    source_keys = list(dict.fromkeys(groups.get(id_, id_) for id_ in deltas if groups))
    if not source_keys:
        source_keys = list(deltas)
    values_by_source: dict[str, list[float]] = defaultdict(list)
    for id_, by_metric in deltas.items():
        key = groups.get(id_, id_) if groups else id_
        values_by_source[key].append(by_metric[metric])
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_replicates):
        sample: list[float] = []
        for _ in range(len(source_keys)):
            key = rng.choice(source_keys)
            sample.extend(values_by_source[key])
        if sample:
            means.append(sum(sample) / len(sample))
    if not means:
        return None, None
    if len(set(round(value, 12) for value in means)) == 1:
        return means[0], means[0]
    tail = (1 - confidence) / 2
    sorted_means = sorted(means)
    low_index = int(tail * (len(sorted_means) - 1))
    high_index = int((1 - tail) * (len(sorted_means) - 1))
    return sorted_means[low_index], sorted_means[high_index]


def breakdown_by_ratio(
    rows: Sequence[PairedRow],
) -> dict[str, list[str]]:
    """ID по категориям R (E9-D3); ID берутся из записей `itersum`."""
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row.method != ITERSUM_METHOD or row.error is not None:
            continue
        if row.usable_tokens <= 0 or row.source_tokens <= 0:
            continue
        groups[ratio_group(row.length_ratio)].append(row.id)
    return dict(groups)


def usage_totals(rows: Sequence[PairedRow]) -> dict[str, dict[str, int]]:
    """Суммарные счётчики по веткам: запросы, токены, кэш, кандидаты."""
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.error is not None:
            continue
        totals[row.method].update(
            {
                "requests": row.requests,
                "input_tokens": row.input_tokens,
                "output_tokens": row.output_tokens,
                "cache_hits": row.cache_hits,
            }
        )
        if row.accepted_candidates is not None:
            totals[row.method]["accepted_candidates"] += row.accepted_candidates
        if row.rejected_candidates is not None:
            totals[row.method]["rejected_candidates"] += row.rejected_candidates
    return {
        method: {name: int(value) for name, value in counter.items()}
        for method, counter in totals.items()
    }
