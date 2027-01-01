"""H10-D5b: точность предпочтений и ранговые корреляции (веха 3).

D5b.4 реализуется чистыми функциями над парами ``(элемент, оценка, F1)`` и
сравнениями ``(ид, выбор, f1_left, f1_right[, страта])``: парные сравнения
внутри задания (для C — внутри якоря), верный порядок F1 — 1, равенство
метрики в пределах 1e−12 — 0.5, инверсия — 0; уникальный лучший ответ
получает 1/k, если он среди k максимумов метрики. Среднее внутри задания,
затем по заданиям. Человеческие ничьи и ``insufficient`` уходят из
знаменателей и отчитываются долями. ρ Спирмена — со средними рангами,
τ-b Кендалла — с учётом ничьих, Пирсон — после вычитания средних по заданиям.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

METRIC_TIE = 1e-12


@dataclass(frozen=True)
class PairAccuracy:
    """Результат D5b.4 для A/B: точность парных сравнений и кредит лучшему."""

    accuracy: float | None
    unique_best: float | None
    comparisons: int
    excluded_ties: int
    excluded_tie_share: float
    tasks: int


@dataclass(frozen=True)
class ComparisonAccuracy:
    """Результат D5b.4 для C: точность предпочтений по якорям и стратам."""

    accuracy: float | None
    comparisons: int
    excluded_ties: int
    excluded_insufficient: int
    excluded_share: float
    by_stratum: dict[str, float | None]
    anchors: int


def pair_level_accuracy(
    by_task: Mapping[str, Sequence[tuple[str, float, float]]],
) -> PairAccuracy:
    """Точность порядка F1 против человеческих оценок (D5b.4, треки A/B).

    Внутри задания сравниваются все пары с неравными оценками: верный
    порядок F1 — 1, |ΔF1| ≤ 1e−12 — 0.5, иначе 0. Среднее — внутри задания,
    затем по заданиям (задания без сравнений не входят). Уникальный лучший
    по людям ответ получает 1/k, если он среди k максимумов метрики;
    кредит считается только при единственном человеческом максимуме.
    """
    task_means: list[float] = []
    credits: list[float] = []
    comparisons = 0
    excluded_ties = 0
    total_pairs = 0
    tasks = 0
    for items in by_task.values():
        rows = list(items)
        if len(rows) < 2:
            continue
        tasks += 1
        values: list[float] = []
        best_rating = max(rating for _, rating, _ in rows)
        best_holders = [item for item, rating, _ in rows if rating == best_rating]
        credit: float | None = None
        if len(best_holders) == 1:
            best_f1 = max(f1 for _, _, f1 in rows)
            winners = [(item, f1) for item, _, f1 in rows if f1 == best_f1]
            credit = (
                1.0 / len(winners)
                if best_holders[0] in [item for item, _ in winners]
                else 0.0
            )
            credits.append(credit)
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                _, rating_a, f1_a = rows[left]
                _, rating_b, f1_b = rows[right]
                total_pairs += 1
                if rating_a == rating_b:
                    excluded_ties += 1
                    continue
                comparisons += 1
                if abs(f1_a - f1_b) <= METRIC_TIE:
                    values.append(0.5)
                elif (rating_a > rating_b) == (f1_a > f1_b):
                    values.append(1.0)
                else:
                    values.append(0.0)
        if values:
            task_means.append(sum(values) / len(values))
    return PairAccuracy(
        accuracy=(sum(task_means) / len(task_means)) if task_means else None,
        unique_best=(sum(credits) / len(credits)) if credits else None,
        comparisons=comparisons,
        excluded_ties=excluded_ties,
        excluded_tie_share=(excluded_ties / total_pairs) if total_pairs else 0.0,
        tasks=tasks,
    )


def comparison_accuracy(
    by_anchor: Mapping[str, Sequence[tuple[Any, ...]]],
) -> ComparisonAccuracy:
    """Точность предпочтений C: выбор людей против порядка F1 (D5b.4).

    ``выбор ∈ {left, right, tie, insufficient}``; порядок метрики: левая выше —
    left, |ΔF1| ≤ 1e−12 — ничья, иначе right. Верно — 1, ничья метрики — 0.5,
    иначе 0. Человеческие ничьи и ``insufficient`` уходят из знаменателей.
    Среднее внутри якоря, затем по якорям; страты easy/hard/late отдельно.
    """
    anchor_means: list[float] = []
    comparisons = 0
    excluded_ties = 0
    excluded_insufficient = 0
    total = 0
    anchors = 0
    strata: dict[str, list[float]] = defaultdict(list)
    for rows in by_anchor.values():
        if not rows:
            continue
        anchors += 1
        values: list[float] = []
        for row in rows:
            _, choice, f1_left, f1_right = row[:4]
            stratum = row[4] if len(row) > 4 else None
            total += 1
            if choice == "tie":
                excluded_ties += 1
                continue
            if choice == "insufficient":
                excluded_insufficient += 1
                continue
            comparisons += 1
            if abs(f1_left - f1_right) <= METRIC_TIE:
                value = 0.5
            else:
                metric_side = "left" if f1_left > f1_right else "right"
                value = 1.0 if choice == metric_side else 0.0
            values.append(value)
            if stratum is not None:
                strata[stratum].append(value)
        if values:
            anchor_means.append(sum(values) / len(values))
    return ComparisonAccuracy(
        accuracy=(sum(anchor_means) / len(anchor_means)) if anchor_means else None,
        comparisons=comparisons,
        excluded_ties=excluded_ties,
        excluded_insufficient=excluded_insufficient,
        excluded_share=((excluded_ties + excluded_insufficient) / total) if total else 0.0,
        by_stratum={
            key: (sum(values) / len(values)) if values else None
            for key, values in sorted(strata.items())
        },
        anchors=anchors,
    )


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Ранги со средним при ничьих; возвращаются по позициям входа."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + 1 + end) / 2.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y):
        raise ValueError("length mismatch")
    n = len(x)
    if n < 2:
        return None
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    co = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y, strict=True))
    var_x = sum((xi - mean_x) ** 2 for xi in x)
    var_y = sum((yi - mean_y) ** 2 for yi in y)
    if var_x == 0.0 or var_y == 0.0:
        return None
    return co / math.sqrt(var_x * var_y)


def spearman_avg_ranks(x: Sequence[float], y: Sequence[float]) -> float | None:
    """ρ Спирмена со средними рангами при ничьих (D5b.4); постоянный столбец — None."""
    if len(x) != len(y):
        raise ValueError("length mismatch")
    if len(x) < 2:
        return None
    return _pearson(_average_ranks(x), _average_ranks(y))


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """τ-b Кендалла с учётом ничьих (D5b.4); без пар с различиями — None."""
    if len(x) != len(y):
        raise ValueError("length mismatch")
    n = len(x)
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for left in range(n):
        for right in range(left + 1, n):
            dx = x[left] - x[right]
            dy = y[left] - y[right]
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + ties_x) * (concordant + discordant + ties_y)
    )
    if denominator == 0.0:
        return None
    return (concordant - discordant) / denominator


def centered_pearson(
    x: Sequence[float], y: Sequence[float], groups: Sequence[str]
) -> float | None:
    """Пирсон после вычитания средних по заданиям отдельно для x и y (D5b.4)."""
    if len(x) != len(y) or len(x) != len(groups):
        raise ValueError("length mismatch")
    means_x: dict[str, float] = {}
    means_y: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for xi, yi, group in zip(x, y, groups, strict=True):
        means_x[group] = means_x.get(group, 0.0) + xi
        means_y[group] = means_y.get(group, 0.0) + yi
        counts[group] += 1
    for group in means_x:
        means_x[group] /= counts[group]
        means_y[group] /= counts[group]
    centered_x = [xi - means_x[group] for xi, group in zip(x, groups, strict=True)]
    centered_y = [yi - means_y[group] for yi, group in zip(y, groups, strict=True)]
    return _pearson(centered_x, centered_y)
