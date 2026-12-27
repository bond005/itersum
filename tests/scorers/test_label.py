"""F1 tests: Bernoulli labeling and the positive-share gate (F1 examples 1, 3, 5)."""

import pytest
from train.label import (
    bernoulli_labels,
    build_grammar_only_records,
    check_positive_share,
    combine_signal,
    group_mean,
    harmonic_mean,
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


def test_combine_signal_grammar_only() -> None:
    assert combine_signal(0.7, signal="grammar") == 0.7
    assert combine_signal(0.7, 0.1, signal="grammar") == 0.7  # r игнорируется
    with pytest.raises(InvalidConfigError, match="outside"):
        combine_signal(1.2, signal="grammar")


def test_combine_signal_combined() -> None:
    assert combine_signal(0.8, 0.2, signal="combined") == pytest.approx(
        harmonic_mean(0.8, 0.2)
    )
    with pytest.raises(InvalidConfigError):
        combine_signal(0.8, signal="combined")  # без r комбинировать нечего
    with pytest.raises(InvalidConfigError, match="signal"):
        combine_signal(0.5, 0.5, signal="geometric")


def test_group_mean() -> None:
    values = [0.1, 0.9, 0.4, 0.8]
    groups = [0, 0, 1, 1]
    assert group_mean(values, groups, 2) == [pytest.approx(0.5), pytest.approx(0.6)]
    assert group_mean([0.3], [0], 1) == [0.3]
    with pytest.raises(InvalidConfigError, match="empty"):
        group_mean([0.3], [0], 2)  # группа 1 без значений


def test_build_grammar_only_records() -> None:
    records = [
        {"text": "a", "p": 0.9, "label": 1, "source": "wikipedia", "split": "test",
         "provenance": {"x": 1}},
        {"text": "b", "p": 0.2, "label": 0, "source": "summaries", "split": "train",
         "provenance": {}},
    ]
    components = {"a": 0.8, "b": 0.4}
    out = build_grammar_only_records(records, components, seed=42)
    assert len(out) == 2
    first = out[0]
    assert first["text"] == "a"
    assert first["p"] == 0.8
    assert first["p_grammar"] == 0.8  # контракт провенанса: компонент сохранён
    assert first["source"] == "wikipedia"
    assert first["split"] == "test"
    assert first["provenance"] == {"x": 1}
    # метки — бернуллиевские от новой p с тем же seed (воспроизводимость)
    assert [row["label"] for row in out] == bernoulli_labels(
        [row["p"] for row in out], seed=42
    )


def test_build_grammar_only_records_missing_component() -> None:
    records = [{"text": "a", "p": 0.9, "label": 1, "source": "summaries"}]
    with pytest.raises(InvalidConfigError, match="without a grammar score"):
        build_grammar_only_records(records, {}, seed=42)
