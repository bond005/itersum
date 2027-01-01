"""H10-D5b веха 3: ресемплинг целых групп и интервалы Бонферрони (офлайн).

D5b.6: розыгрыши с возвращением наблюдаемого числа групп ``default_rng(42)``,
10 000 реплик, все строки и кратности сохраняются; парные разности используют
одинаковые розыгрыши индексов; подтверждающие интервалы H1/H2 — процентили
0.625/99.375 (``linear``), прочие — исследовательские 2.5/97.5; более 1%
неопределённых реплик делают подтверждающие интервалы недействительными;
выбор на development повторяется на 2 000 кластерных розыгрышах с частотами
семейств и слоёв. Одна компонента интервала не даёт.
"""

from __future__ import annotations

import numpy as np
import pytest

from itersum.evaluation.h10.resampling import (
    draw_indices,
    interval,
    selection_frequencies,
    undefined_share,
)

DEFAULT_RNG = np.random.default_rng(42)


class TestDrawIndices:
    def test_reproducible_default(self):
        first = draw_indices(4, 5)
        second = draw_indices(4, 5)
        assert np.array_equal(first, second)

    def test_pinned_first_draws(self):
        expected = np.array(
            [[0, 3, 2, 1], [1, 3, 0, 2], [0, 0, 2, 3], [2, 3, 2, 3], [2, 0, 3, 1]]
        )
        assert np.array_equal(draw_indices(4, 5), expected)

    def test_shape_and_bounds(self):
        draws = draw_indices(7, 100)
        assert draws.shape == (100, 7)
        assert draws.min() >= 0 and draws.max() <= 6

    def test_explicit_rng(self):
        rng = np.random.default_rng(1)
        draws = draw_indices(3, 4, rng=rng)
        rng2 = np.random.default_rng(1)
        expected = np.stack([rng2.integers(0, 3, size=3) for _ in range(4)])
        assert np.array_equal(draws, expected)

    def test_one_component_gives_no_interval(self):
        with pytest.raises(ValueError):
            draw_indices(1, 10)

    def test_zero_groups_rejected(self):
        with pytest.raises(ValueError):
            draw_indices(0, 10)


class TestInterval:
    def test_confirmatory_bonferroni(self):
        values = list(range(101))
        lower, upper = interval(values, confirmatory=True)
        assert lower == pytest.approx(0.625)
        assert upper == pytest.approx(99.375)

    def test_exploratory(self):
        values = list(range(101))
        lower, upper = interval(values, confirmatory=False)
        assert lower == pytest.approx(2.5)
        assert upper == pytest.approx(97.5)

    def test_linear_interpolation(self):
        # Процентиль 50 от [0, 10] → 5 (линейная интерполяция).
        lower, upper = interval([0.0, 10.0], confirmatory=False)
        assert lower == pytest.approx(0.25)
        assert upper == pytest.approx(9.75)

    def test_ignores_nonfinite(self):
        values = [np.nan, 0.0, 1.0, np.nan, 2.0]
        lower, upper = interval(values, confirmatory=False)
        assert lower == pytest.approx(0.05)
        assert upper == pytest.approx(1.95)

    def test_all_nonfinite_rejected(self):
        with pytest.raises(ValueError):
            interval([np.nan, np.nan], confirmatory=False)


class TestUndefinedShare:
    def test_share(self):
        assert undefined_share([1.0, np.nan, 2.0, np.inf]) == pytest.approx(0.5)

    def test_zero(self):
        assert undefined_share([1.0, 2.0]) == 0.0

    def test_empty(self):
        assert undefined_share([]) == 0.0


class TestSelectionFrequencies:
    def test_family_and_layer_counts(self):
        observed = ["g1", "g2", "g3"]

        def select(groups):
            key = sorted(groups)[0]
            return (key, 1 if key == "g1" else 2)

        result = selection_frequencies(observed, select, n_draws=50, rng=DEFAULT_RNG)
        assert result["draws"] == 50
        assert sum(result["family"].values()) == 50
        assert sum(result["layer"].values()) == 50
        assert set(result["family"]) <= {"g1", "g2", "g3"}
        assert result["undefined"] == 0

    def test_undefined_draws_counted(self):
        def select(_groups):
            return None

        result = selection_frequencies(["g1", "g2"], select, n_draws=20, rng=DEFAULT_RNG)
        assert result["undefined"] == 20
        assert result["family"] == {}

    def test_reproducible(self):
        def select(groups):
            return ("g" + str(len(groups)), 3)

        first = selection_frequencies(["a", "b"], select, n_draws=30)
        second = selection_frequencies(["a", "b"], select, n_draws=30)
        assert first == second


class TestDrawIndicesEdge:
    def test_zero_draws_rejected(self):
        with pytest.raises(ValueError, match="n_draws"):
            draw_indices(2, 0)

    def test_negative_draws_rejected(self):
        with pytest.raises(ValueError, match="n_draws"):
            draw_indices(2, -1)
