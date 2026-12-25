"""F1 tests: Bernoulli labeling and the positive-share gate (F1 examples 1, 3, 5)."""

import pytest
from train.label import (
    bernoulli_labels,
    check_positive_share,
    positive_share,
    readability_probability,
)

from itersum.exceptions import InvalidConfigError


def test_bernoulli_extremes() -> None:
    assert bernoulli_labels([0.0] * 10, seed=1) == [0] * 10
    assert bernoulli_labels([1.0] * 10, seed=1) == [1] * 10


def test_bernoulli_determinism() -> None:
    probs = [0.5] * 100
    assert bernoulli_labels(probs, seed=42) == bernoulli_labels(probs, seed=42)
    assert bernoulli_labels(probs, seed=42) != bernoulli_labels(probs, seed=43)


def test_bernoulli_probability_out_of_range() -> None:
    with pytest.raises(InvalidConfigError, match="outside"):
        bernoulli_labels([1.5], seed=1)


def test_harmonic_mean_combination() -> None:
    from train.label import harmonic_mean

    assert harmonic_mean(1.0, 1.0) == pytest.approx(1.0)
    assert harmonic_mean(0.5, 0.5) == pytest.approx(0.5)
    assert harmonic_mean(0.8, 0.2) == pytest.approx(0.32)  # строже арифметического 0.5
    assert harmonic_mean(0.0, 0.9) == 0.0
    assert harmonic_mean(0.0, 0.0) == 0.0
    with pytest.raises(InvalidConfigError, match="outside"):
        harmonic_mean(1.2, 0.5)


def test_positive_share_gate() -> None:
    assert positive_share([]) == 0.0
    assert positive_share([1, 1, 0, 0]) == 0.5
    check_positive_share(0.2)
    check_positive_share(0.8)
    with pytest.raises(InvalidConfigError, match="outside"):
        check_positive_share(0.19)
    with pytest.raises(InvalidConfigError, match="outside"):
        check_positive_share(0.81)


def test_readability_probability_mapping() -> None:
    assert readability_probability(20) == 0.0
    assert readability_probability(1) == 1.0
    assert readability_probability(10.5) == pytest.approx(0.5)
    # вырожденные скоры клампятся, а не отвергаются (как в рантайме)
    assert readability_probability(0.5) == 1.0
    assert readability_probability(25.0) == 0.0
