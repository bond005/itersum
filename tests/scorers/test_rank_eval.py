"""Rank-quality diagnostics tests (F1-D19, spec example 11).

Офлайн: numpy-модуль без загрузки модели; студенты-фейки с известным
правильным порядком. Зазоры в тестах — степени двойки (бинарно точные),
чтобы границы бакетов не зависели от ошибок float-представления.
"""

import pytest
from rank_eval import (
    GROUP_SIZES,
    evaluate_ranking,
    format_report,
    gap_ordering,
    group_simulation,
)

from itersum.exceptions import InvalidConfigError

BUCKETS_128 = [k / 128 for k in range(128)]  # Δp кратно 2^-7 — все бакеты заполнены


def test_gap_ordering_perfect_student() -> None:
    stats = gap_ordering(BUCKETS_128, BUCKETS_128)
    filled = [label for label, st in stats.items() if st.n_pairs > 0]
    assert len(filled) >= 7  # заполнены почти все бакеты
    for label in filled:
        st = stats[label]
        assert st.n_pairs > 0
        assert st.accuracy == 1.0
        assert st.student_ties == 0


def test_gap_ordering_anticorrelated_student() -> None:
    p = BUCKETS_128
    s = [1.0 - x for x in p]
    stats = gap_ordering(p, s)
    for st in stats.values():
        if st.n_pairs > 0:
            assert st.accuracy == 0.0


def test_gap_ordering_constant_student_all_ties() -> None:
    p = BUCKETS_128
    stats = gap_ordering(p, [0.5] * len(p))
    total_pairs = 0
    for st in stats.values():
        total_pairs += st.n_pairs
        if st.n_pairs > 0:
            assert st.accuracy == 0.0
            assert st.student_ties == st.n_pairs
    expected = len(p) * (len(p) - 1) // 2
    assert total_pairs == expected


def test_bucket_boundaries() -> None:
    # Δp = 0.0625 (2^-4) → бакет [0.05, 0.10); студент перепутал порядок.
    stats = gap_ordering([0.5, 0.5625], [1.0, 0.0])
    non_empty = {label: st for label, st in stats.items() if st.n_pairs > 0}
    assert list(non_empty) == ["0.05-0.10"]
    st = non_empty["0.05-0.10"]
    assert st.n_pairs == 1
    assert st.accuracy == 0.0
    # Δp = 0.1 ровно (0.2 − 0.1 точно в IEEE: мантиссы совпадают) →
    # принадлежит [0.10, 0.20), а не [0.05, 0.10).
    stats = gap_ordering([0.1, 0.2], [0.1, 0.2])
    non_empty = {label for label, st in stats.items() if st.n_pairs > 0}
    assert non_empty == {"0.10-0.20"}


def test_exact_teacher_ties_excluded() -> None:
    # пара (0.5, 0.5) — неопределённый порядок; остаются только 2 пары.
    stats = gap_ordering([0.5, 0.5, 0.25], [0.5, 0.5, 0.25])
    st = stats["0.20-0.30"]
    assert st.n_pairs == 2
    assert st.accuracy == 1.0
    for label, other in stats.items():
        if label != "0.20-0.30":
            assert other.n_pairs == 0


def test_chunked_matches_single_chunk() -> None:
    p = BUCKETS_128
    # «студент» с детерминированной перестановкой половины скоров
    s = [x if i % 2 == 0 else 1.0 - x for i, x in enumerate(p)]
    single = gap_ordering(p, s)
    chunked = gap_ordering(p, s, chunk_size=7)
    assert single.keys() == chunked.keys()
    for label in single:
        assert single[label] == chunked[label]


def test_length_and_empty_errors() -> None:
    with pytest.raises(InvalidConfigError):
        gap_ordering([0.1, 0.2], [0.1])
    with pytest.raises(InvalidConfigError):
        gap_ordering([], [])
    with pytest.raises(InvalidConfigError):
        group_simulation([0.1, 0.2], [0.1, 0.2], [True, False])
    with pytest.raises(InvalidConfigError):
        evaluate_ranking([], [], [])


def test_group_simulation_perfect_student() -> None:
    n = 20
    p = [0.05 + 0.9 * i / (n - 1) for i in range(n)]
    groups = group_simulation(p, p, [True] * n, trials=2000)
    assert set(groups) == set(GROUP_SIZES)
    for st in groups.values():
        assert st.top1 == 1.0
        assert st.in_top2 == 1.0
        assert st.worst_pick_spread == 0.0
        assert st.spread_groups > 0  # разброс ≥ 0.3 гарантирован на этих p


def test_group_simulation_anticorrelated_student() -> None:
    n = 20
    p = [0.05 + 0.9 * i / (n - 1) for i in range(n)]
    s = [1.0 - x for x in p]
    groups = group_simulation(p, s, [True] * n, trials=2000)
    for st in groups.values():
        assert st.top1 == 0.0
        assert st.worst_pick_spread == 1.0
        assert st.spread_groups > 0


def test_group_simulation_non_summaries_excluded() -> None:
    n = 8
    p = [0.05 + 0.9 * i / (n - 1) for i in range(n)]
    base = group_simulation(p, p, [True] * n, trials=500)
    # не-саммари с дикими значениями не должны влиять на результат
    p_mixed = p + [0.0, 1.0, 0.5]
    s_mixed = p + [1.0, 0.0, 0.7]
    mixed = group_simulation(p_mixed, s_mixed, [True] * n + [False] * 3, trials=500)
    assert base == mixed


def test_group_simulation_too_few_summaries() -> None:
    n = 4  # меньше max(GROUP_SIZES) = 8
    p = [0.1 * i for i in range(n)]
    with pytest.raises(InvalidConfigError):
        group_simulation(p, p, [True] * n, trials=100)


def test_no_summary_sources_skips_groups() -> None:
    report = evaluate_ranking([0.1, 0.6], [0.1, 0.6], [False, False])
    assert report.groups == {}
    assert report.ordering["0.40-0.60"].accuracy == 1.0
    text = format_report(report)
    assert "skipped" in text


def test_evaluate_ranking_and_format_report() -> None:
    n = 12
    p = [0.05 + 0.9 * i / (n - 1) for i in range(n)]
    report = evaluate_ranking(p, p, [True] * n, trials=500)
    assert report.ordering["0.40-0.60"].n_pairs > 0
    assert report.groups[4].top1 == 1.0
    text = format_report(report)
    assert "0.05-0.10" in text
    assert "K=4" in text and "K=8" in text
    assert report.ordering["0.80-1.00"].n_pairs > 0
    assert report.ordering["0.80-1.00"].accuracy == 1.0
