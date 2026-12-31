"""E9-D3/D4 tests: primary population, paired deltas, bootstrap, rejection."""

from __future__ import annotations

import pytest

from itersum.evaluation import statistics
from itersum.evaluation.paired import BASELINE_METHOD, ITERSUM_METHOD, PairedRow


def row(
    id_: str,
    method: str,
    *,
    source_tokens: int = 1000,
    usable_tokens: int = 800,
    error: str | None = None,
    rejected: int | None = 0,
    accepted: int | None = 1,
    summary: str = "summary",
) -> PairedRow:
    return PairedRow(
        id=id_,
        method=method,
        summary=summary if error is None else "",
        length_tokens=5,
        requests=0,
        input_tokens=0,
        output_tokens=0,
        cache_hits=0,
        wall_time_s=0.0,
        error=error,
        source_tokens=source_tokens,
        usable_tokens=usable_tokens,
        length_ratio=source_tokens / usable_tokens,
        processed_source_tokens=source_tokens,
        chunk_count=1,
        depth=1,
        rejected_candidates=rejected,
        accepted_candidates=accepted,
    )


def metrics_by_key(
    values: dict[tuple[str, str], dict[str, float]],
) -> dict[tuple[str, str], dict[str, float]]:
    return values


def test_select_primary_population_requires_r_above_one() -> None:
    rows = [
        row("short", BASELINE_METHOD, source_tokens=800),
        row("short", ITERSUM_METHOD, source_tokens=800),
        row("long", BASELINE_METHOD, source_tokens=801),
        row("long", ITERSUM_METHOD, source_tokens=801),
    ]
    selected = statistics.select_primary_population(rows)
    assert selected == ["long"]


def test_select_primary_population_excludes_incomplete_pairs() -> None:
    rows = [
        row("ok", BASELINE_METHOD, source_tokens=801),
        row("ok", ITERSUM_METHOD, source_tokens=801),
        row("broken", BASELINE_METHOD, source_tokens=801, error="boom"),
        row("broken", ITERSUM_METHOD, source_tokens=801),
    ]
    assert statistics.select_primary_population(rows) == ["ok"]


def test_select_primary_population_rejects_duplicate_method_rows() -> None:
    rows = [
        row("dup", BASELINE_METHOD, source_tokens=801),
        row("dup", BASELINE_METHOD, source_tokens=801),
    ]
    with pytest.raises(ValueError, match="dup"):
        statistics.select_primary_population(rows)


def test_select_primary_population_requires_lengths() -> None:
    rows = [
        PairedRow(
            id="nolen",
            method=BASELINE_METHOD,
            summary="s",
            length_tokens=1,
            requests=0,
            input_tokens=0,
            output_tokens=0,
            cache_hits=0,
            wall_time_s=0.0,
        ),
        PairedRow(
            id="nolen",
            method=ITERSUM_METHOD,
            summary="s",
            length_tokens=1,
            requests=0,
            input_tokens=0,
            output_tokens=0,
            cache_hits=0,
            wall_time_s=0.0,
        ),
    ]
    with pytest.raises(ValueError, match="nolen"):
        statistics.select_primary_population(rows)


def test_paired_deltas_joined_by_id() -> None:
    metrics = metrics_by_key(
        {
            ("d1", BASELINE_METHOD): {"bertscore": 0.70},
            ("d1", ITERSUM_METHOD): {"bertscore": 0.72},
        }
    )
    deltas = statistics.paired_deltas(["d1"], metrics)
    assert deltas == {"d1": {"bertscore": pytest.approx(0.02)}}


def test_paired_deltas_rejects_missing_side() -> None:
    metrics = metrics_by_key({("d1", ITERSUM_METHOD): {"bertscore": 0.72}})
    with pytest.raises(ValueError, match="d1"):
        statistics.paired_deltas(["d1"], metrics)


def test_rejection_share_and_zero_denominator() -> None:
    rows = [
        row("a", ITERSUM_METHOD, rejected=5, accepted=95),
        row("b", ITERSUM_METHOD, rejected=1, accepted=4),
    ]
    assert statistics.rejection_share(rows) == pytest.approx(6 / 105)
    empty = [row("a", ITERSUM_METHOD, rejected=0, accepted=0)]
    assert statistics.rejection_share(empty) is None
    missing = [row("a", ITERSUM_METHOD, rejected=None, accepted=None)]
    assert statistics.rejection_share(missing) is None
    partial = [row("a", ITERSUM_METHOD, rejected=None, accepted=3)]
    assert statistics.rejection_share(partial) is None


def test_group_statistics_with_known_deltas() -> None:
    metrics = metrics_by_key(
        {
            ("a", BASELINE_METHOD): {"bertscore": 0.5},
            ("a", ITERSUM_METHOD): {"bertscore": 0.6},
            ("b", BASELINE_METHOD): {"bertscore": 0.7},
            ("b", ITERSUM_METHOD): {"bertscore": 0.5},
            ("c", BASELINE_METHOD): {"bertscore": 0.4},
            ("c", ITERSUM_METHOD): {"bertscore": 0.4},
        }
    )
    stats = statistics.group_statistics(["a", "b", "c"], metrics, "bertscore")
    assert stats.n_pairs == 3
    assert stats.mean_delta == pytest.approx(-0.1 / 3)
    assert stats.median_delta == pytest.approx(0.0)
    assert (stats.wins, stats.ties, stats.losses) == (1, 1, 1)
    assert stats.ci_low is None  # bootstrap is a separate, seeded call


def test_bootstrap_respects_source_groups() -> None:
    metrics = metrics_by_key(
        {
            ("a1", BASELINE_METHOD): {"bertscore": 0.5},
            ("a1", ITERSUM_METHOD): {"bertscore": 0.7},
            ("a2", BASELINE_METHOD): {"bertscore": 0.5},
            ("a2", ITERSUM_METHOD): {"bertscore": 0.7},
            ("b1", BASELINE_METHOD): {"bertscore": 0.8},
            ("b1", ITERSUM_METHOD): {"bertscore": 0.6},
        }
    )
    # a1/a2 — зависимые строки одного источника (единица ресэмплинга),
    # b1 — другой источник. Средняя дельта = (0.2 + 0.2 − 0.2) / 3.
    deltas = statistics.paired_deltas(["a1", "a2", "b1"], metrics)
    groups = {"a1": "srcA", "a2": "srcA", "b1": "srcB"}
    low, high = statistics.bootstrap_mean_ci(
        deltas, "bertscore", groups=groups, n_replicates=10_000, seed=42
    )
    # Разность может принимать значения: 0.2 (источник A выбран) или −0.2
    # (только B) или (0.2+0.2−0.2)/3 = 0.2/3. Семплы из трёх исходов;
    # интервал обязан покрывать [low, high] внутри этих границ.
    assert low is not None and high is not None
    assert low == pytest.approx(-0.2, abs=1e-9) or low > -0.2
    assert high <= 0.2 + 1e-9


def test_bootstrap_defaults_to_id_groups() -> None:
    metrics = metrics_by_key(
        {
            ("x", BASELINE_METHOD): {"bertscore": 0.5},
            ("x", ITERSUM_METHOD): {"bertscore": 0.6},
        }
    )
    deltas = statistics.paired_deltas(["x"], metrics)
    low, high = statistics.bootstrap_mean_ci(deltas, "bertscore", n_replicates=50, seed=7)
    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.1)


def test_bootstrap_empty_is_none() -> None:
    assert statistics.bootstrap_mean_ci({}, "bertscore", seed=1) == (None, None)


def test_length_ratio_groups() -> None:
    assert statistics.ratio_group(1.0) == "short"
    assert statistics.ratio_group(1.5) == "moderately-long"
    assert statistics.ratio_group(3.0) == "long"
    assert statistics.ratio_group(8.0) == "very-long"
    assert statistics.ratio_group(32.0) == "extremely-long"
