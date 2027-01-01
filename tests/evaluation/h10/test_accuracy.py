"""H10-D5b веха 3: точность предпочтений, ρ Спирмена, τ-b Кендалла (офлайн).

D5b.4: внутри задания сравниваются все пары с неравными человеческими
оценками; верный порядок F1 — 1, равенство метрики в пределах 1e−12 — 0.5,
инверсия — 0. Уникальный лучший ответ получает 1/k, если он среди k
максимумов метрики. Среднее внутри задания, затем по заданиям; для C — внутри
якоря, затем по якорям. Ничьи и ``insufficient`` уходят из знаменателей и
отчитываются долями; страты easy/hard отдельно.
"""

from __future__ import annotations

import math

import pytest

from itersum.evaluation.h10.accuracy import (
    centered_pearson,
    comparison_accuracy,
    kendall_tau_b,
    pair_level_accuracy,
    spearman_avg_ranks,
)


class TestPairLevel:
    def test_contract_example(self):
        result = pair_level_accuracy(
            {"t1": [("a", 0.9, 0.8), ("b", 0.5, 0.7), ("c", 0.5, 0.6)]}
        )
        assert result.accuracy == pytest.approx(1.0)
        assert result.unique_best == pytest.approx(1.0)
        assert result.comparisons == 2
        assert result.excluded_ties == 1
        assert result.excluded_tie_share == pytest.approx(1 / 3)

    def test_metric_tie_gives_half(self):
        result = pair_level_accuracy({"t1": [("a", 0.9, 0.7), ("b", 0.5, 0.7)]})
        assert result.accuracy == pytest.approx(0.5)
        assert result.comparisons == 1
        assert result.excluded_ties == 0

    def test_reversal_gives_zero(self):
        result = pair_level_accuracy({"t1": [("a", 0.9, 0.4), ("b", 0.5, 0.8)]})
        assert result.accuracy == pytest.approx(0.0)

    def test_average_within_task_then_across(self):
        # t1: 2/2 верных; t2: 0/1; среднее по заданиям (1 + 0) / 2 = 0.5,
        # а не 2/3 по всем сравнениям.
        result = pair_level_accuracy(
            {
                "t1": [("a", 0.9, 0.8), ("b", 0.5, 0.6), ("c", 0.5, 0.7)],
                "t2": [("d", 0.9, 0.1), ("e", 0.2, 0.9)],
            }
        )
        assert result.accuracy == pytest.approx(0.5)
        assert result.comparisons == 3

    def test_unique_best_credit_fraction(self):
        # Лучший по людям единственный (a), метрика делит максимум между a и b:
        # k = 2, лучший среди них → 1/2.
        result = pair_level_accuracy({"t1": [("a", 0.9, 0.8), ("b", 0.5, 0.8), ("c", 0.5, 0.4)]})
        assert result.unique_best == pytest.approx(0.5)

    def test_unique_best_misses_metric_max(self):
        result = pair_level_accuracy({"t1": [("a", 0.9, 0.2), ("b", 0.5, 0.9)]})
        assert result.unique_best == pytest.approx(0.0)

    def test_human_best_tied_no_credit(self):
        # Лучшие по людям делят максимум → кредит не начисляется, сравнения с
        # третьим ответом считаются как обычно.
        result = pair_level_accuracy(
            {"t1": [("a", 0.9, 0.8), ("b", 0.9, 0.6), ("c", 0.5, 0.4)]}
        )
        assert result.unique_best is None
        assert result.accuracy == pytest.approx(1.0)

    def test_all_ties_undefined(self):
        result = pair_level_accuracy({"t1": [("a", 0.5, 0.7), ("b", 0.5, 0.8)]})
        assert result.accuracy is None
        assert result.comparisons == 0
        assert result.excluded_ties == 1

    def test_single_item_task_contributes_nothing(self):
        result = pair_level_accuracy(
            {"t1": [("a", 0.9, 0.8), ("b", 0.5, 0.6)], "t2": [("c", 0.9, 0.8)]}
        )
        assert result.accuracy == pytest.approx(1.0)
        assert result.tasks == 1

    def test_metric_tie_epsilon(self):
        # Разность ровно 1e−12 — ничья; больше — нет.
        tied = pair_level_accuracy({"t": [("a", 0.9, 0.7), ("b", 0.5, 0.7 + 1e-12)]})
        assert tied.accuracy == pytest.approx(0.5)
        apart = pair_level_accuracy({"t": [("a", 0.9, 0.7), ("b", 0.5, 0.7 + 1e-11)]})
        assert apart.accuracy == pytest.approx(0.0)


class TestComparison:
    def test_correct_and_reversal(self):
        result = comparison_accuracy(
            {
                "an1": [
                    ("c1", "left", 0.9, 0.3),
                    ("c2", "right", 0.3, 0.9),
                    ("c3", "right", 0.4, 0.9),
                ]
            }
        )
        # c1: левая метрика выше → 1; c2: 1; c3: 1 → 1.0
        assert result.accuracy == pytest.approx(1.0)

    def test_reversal_zero_and_average_within_anchor(self):
        result = comparison_accuracy(
            {
                "an1": [("c1", "left", 0.3, 0.9), ("c2", "left", 0.9, 0.3)],
                "an2": [("c3", "left", 0.9, 0.3)],
            }
        )
        # an1: 0.5, an2: 1.0 → среднее 0.75 (а не 2/3 по сравнениям).
        assert result.accuracy == pytest.approx(0.75)

    def test_metric_tie_half(self):
        result = comparison_accuracy({"an": [("c", "left", 0.7, 0.7)]})
        assert result.accuracy == pytest.approx(0.5)

    def test_excluded_human_tie_and_insufficient(self):
        result = comparison_accuracy(
            {
                "an": [
                    ("c1", "tie", 0.9, 0.3),
                    ("c2", "insufficient", 0.3, 0.9),
                    ("c3", "left", 0.9, 0.3),
                ]
            }
        )
        assert result.accuracy == pytest.approx(1.0)
        assert result.excluded_ties == 1
        assert result.excluded_insufficient == 1
        assert result.excluded_share == pytest.approx(2 / 3)

    def test_strata_reported_separately(self):
        result = comparison_accuracy(
            {
                "an1": [
                    ("c1", "left", 0.9, 0.3, "easy"),
                    ("c2", "left", 0.3, 0.9, "hard"),
                    ("c3", "left", 0.9, 0.3, "late"),
                ]
            }
        )
        assert result.by_stratum["easy"] == pytest.approx(1.0)
        assert result.by_stratum["hard"] == pytest.approx(0.0)
        assert result.by_stratum["late"] == pytest.approx(1.0)

    def test_all_excluded_undefined(self):
        result = comparison_accuracy({"an": [("c", "tie", 0.9, 0.3)]})
        assert result.accuracy is None


class TestRanks:
    def test_spearman_perfect(self):
        assert spearman_avg_ranks([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
        assert spearman_avg_ranks([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)

    def test_spearman_known(self):
        assert spearman_avg_ranks([1, 2, 3, 4], [2, 1, 4, 3]) == pytest.approx(0.6)

    def test_spearman_average_ranks_ties(self):
        assert spearman_avg_ranks([1, 1, 2], [1, 2, 2]) == pytest.approx(0.5)

    def test_spearman_constant_undefined(self):
        assert spearman_avg_ranks([1, 1, 1], [1, 2, 3]) is None
        assert spearman_avg_ranks([1, 2, 3], [2, 2, 2]) is None

    def test_spearman_length_mismatch(self):
        with pytest.raises(ValueError):
            spearman_avg_ranks([1, 2], [1, 2, 3])

    def test_kendall_perfect(self):
        assert kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
        assert kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)

    def test_kendall_with_ties(self):
        # x=[1,1,2], y=[1,2,1]: c=0, d=1, tx=1, ty=1 → -1/sqrt(2·2) = -0.5.
        assert kendall_tau_b([1, 1, 2], [1, 2, 1]) == pytest.approx(-0.5)
        # x=[1,2,3], y=[1,1,2]: c=2, d=0, ty=1 → 2/sqrt(2·3).
        assert kendall_tau_b([1, 2, 3], [1, 1, 2]) == pytest.approx(2.0 / math.sqrt(6.0))

    def test_kendall_constant_undefined(self):
        assert kendall_tau_b([1, 1], [1, 2]) is None

    def test_kendall_length_mismatch(self):
        with pytest.raises(ValueError):
            kendall_tau_b([1, 2], [1, 2, 3])


class TestCenteredPearson:
    def test_subtracts_task_means(self):
        # Две задачи с противоположными связями: без центрирования корреляция
        # может обмануть, с вычитанием средних по заданию r = -1.
        r = centered_pearson([1, 2, 3, 4], [4, 3, 2, 1], ["a", "a", "b", "b"])
        assert r == pytest.approx(-1.0)

    def test_constant_group_or_column(self):
        assert centered_pearson([1, 2, 3, 4], [1, 1, 1, 1], ["a", "a", "b", "b"]) is None

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            centered_pearson([1, 2], [1], ["a", "b"])
