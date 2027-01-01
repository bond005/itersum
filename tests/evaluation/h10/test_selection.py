"""H10-D5b/D6a: Pearson correlation, winner selection, test contrasts."""

from __future__ import annotations

import pytest

from itersum.evaluation.h10.contracts import parse_config
from itersum.evaluation.h10.errors import NoEligibleChoiceError
from itersum.evaluation.h10.selection import (
    CostInfo,
    evaluate_test,
    pearson,
    select_winners,
)

DEV_TARGETS = {"a1": 0.0, "a2": 0.5, "b1": 1.0}
DEV_SCORES = {
    "gte:8:full": {"a1": 0.1, "a2": 0.5, "b1": 0.9},
    "gte:8:window": {"a1": 0.9, "a2": 0.5, "b1": 0.1},
    "gte:8:prefix": {"a1": 0.2, "a2": 0.2, "b1": 0.2},
    "mnli:19:window": {"a1": 0.2, "a2": 0.8, "b1": 0.6},
    "mbert:9:window": {"a1": 0.4, "a2": 0.4, "b1": 0.4},
}
TEST_TARGETS = {"d1": 0.0, "d2": 0.5, "e1": 1.0}
TEST_SCORES = {
    "gte:8:full": {"d1": 0.8, "d2": 0.5, "e1": 0.2},
    "gte:8:window": {"d1": 0.4, "d2": 0.5, "e1": 0.6},
    "gte:8:prefix": {"d1": 0.4, "d2": 0.4, "e1": 0.4},
    "mnli:19:window": {"d1": 0.1, "d2": 0.5, "e1": 0.9},
}
FIXTURE_MODELS = [
    "gte:8:full",
    "gte:8:window",
    "gte:8:prefix",
    "mnli:19:window",
    "mbert:9:window",
]


def test_pearson_values() -> None:
    x = [0.0, 0.5, 1.0]
    assert pearson(x, [0.1, 0.5, 0.9]) == pytest.approx(1.0, abs=1e-10)
    assert pearson(x, [0.8, 0.5, 0.2]) == pytest.approx(-1.0, abs=1e-10)
    assert pearson(x, [0.2, 0.8, 0.6]) == pytest.approx(0.6546536707079771, abs=1e-10)
    assert pearson(x, [0.4, 0.4, 0.4]) is None
    assert pearson([0.5, 0.5, 0.5], [0.1, 0.2, 0.3]) is None
    assert pearson([], []) is None
    assert pearson([1.0], [1.0]) is None
    with pytest.raises(ValueError):
        pearson([1.0, 2.0], [1.0])


def test_select_winners_fixture_development() -> None:
    result = select_winners(
        [parse_config(model) for model in FIXTURE_MODELS], DEV_TARGETS, DEV_SCORES
    )
    assert result.modern is not None and result.modern.key == "gte"
    assert result.modern.layer == 8 and result.modern.mode == "full"
    assert result.legacy is not None and result.legacy.key == "mnli"
    assert result.legacy.layer == 19 and result.legacy.mode == "window"
    assert result.overall == result.modern
    assert result.undefined == ("gte:8:prefix", "mbert:9:window")
    assert result.r["gte:8:full"] == pytest.approx(1.0, abs=1e-10)
    assert result.r["mnli:19:window"] == pytest.approx(0.6546536707079771, abs=1e-10)
    assert result.r["mbert:9:window"] is None
    assert result.n_items == 3


def test_tie_rule_prefers_lower_latency() -> None:
    configs = [parse_config("gte:1:full"), parse_config("gte:2:full")]
    scores = {"gte:1:full": DEV_SCORES["gte:8:full"], "gte:2:full": DEV_SCORES["gte:8:full"]}
    costs = {
        "gte:1:full": CostInfo(p95_latency_ms=10.0),
        "gte:2:full": CostInfo(p95_latency_ms=5.0),
    }
    result = select_winners(configs, DEV_TARGETS, scores, costs)
    assert result.modern is not None and result.modern.layer == 2


def test_tie_rule_prefers_lower_peak_memory() -> None:
    configs = [parse_config("gte:1:full"), parse_config("gte:2:full")]
    scores = {"gte:1:full": DEV_SCORES["gte:8:full"], "gte:2:full": DEV_SCORES["gte:8:full"]}
    costs = {
        "gte:1:full": CostInfo(peak_bytes=1000),
        "gte:2:full": CostInfo(peak_bytes=500),
    }
    result = select_winners(configs, DEV_TARGETS, scores, costs)
    assert result.modern is not None and result.modern.layer == 2


def test_tie_rule_lexicographic_fallback() -> None:
    configs = [parse_config("gte:2:full"), parse_config("gte:1:full")]
    scores = {"gte:1:full": DEV_SCORES["gte:8:full"], "gte:2:full": DEV_SCORES["gte:8:full"]}
    result = select_winners(configs, DEV_TARGETS, scores)
    assert result.modern is not None and result.modern.layer == 1


def test_all_undefined_raises_no_eligible_choice() -> None:
    configs = [parse_config("mnli:19:window"), parse_config("mbert:9:window")]
    scores = {
        "mnli:19:window": DEV_SCORES["mbert:9:window"],
        "mbert:9:window": DEV_SCORES["mbert:9:window"],
    }
    with pytest.raises(NoEligibleChoiceError):
        select_winners(configs, DEV_TARGETS, scores)


def test_missing_score_is_incomplete_matrix() -> None:
    configs = [parse_config("gte:8:full")]
    scores = {"gte:8:full": {"a1": 0.1, "a2": 0.5}}
    with pytest.raises(ValueError, match="incomplete"):
        select_winners(configs, DEV_TARGETS, scores)


def test_evaluate_test_fixture() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    outcome = evaluate_test(TEST_TARGETS, TEST_SCORES, modern, legacy, delta=0.02)
    assert outcome.r_modern == pytest.approx(-1.0, abs=1e-10)
    assert outcome.r_legacy == pytest.approx(1.0, abs=1e-10)
    assert outcome.r_window == pytest.approx(1.0, abs=1e-10)
    assert outcome.r_prefix is None
    assert outcome.contrasts["H1"] == pytest.approx(-2.0, abs=1e-10)
    assert outcome.contrasts["H2"] == pytest.approx(-2.0, abs=1e-10)
    assert outcome.contrasts["H3"] is None
    assert outcome.undefined == "constant_prefix"
    assert outcome.reasons["H3"] == "constant_prefix"
    assert outcome.decisions["H1"] == "gain_ruled_out"
    assert outcome.decisions["H2"] == "gain_ruled_out"
    assert outcome.decisions["H3"] == "undefined"
    assert outcome.confirmatory is False


def test_evaluate_test_confirmatory_gain() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = dict(TEST_SCORES)
    scores["gte:8:full"] = {"d1": 0.0, "d2": 0.45, "e1": 1.0}  # r≈0.998
    scores["gte:8:window"] = {"d1": 0.5, "d2": 0.5, "e1": 0.6}  # r≈0.866, H2>δ
    scores["mnli:19:window"] = {"d1": 0.0, "d2": 0.1, "e1": 0.9}  # r≈0.912, H1>δ
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.confirmatory is True
    assert outcome.decisions["H1"] == "gain_supported"
    assert outcome.decisions["H2"] == "gain_supported"


def test_evaluate_test_no_modern_winner() -> None:
    legacy = parse_config("mnli:19:window")
    outcome = evaluate_test(TEST_TARGETS, TEST_SCORES, None, legacy, delta=0.02)
    assert outcome.undefined == "no_modern_winner"
    assert outcome.confirmatory is False
    assert outcome.contrasts["H1"] is None


def test_select_winners_no_items() -> None:
    configs = [parse_config("gte:8:full")]
    with pytest.raises(NoEligibleChoiceError):
        select_winners(configs, {}, {"gte:8:full": {}})


def test_select_winners_missing_configuration() -> None:
    configs = [parse_config("gte:8:full"), parse_config("mnli:19:window")]
    scores = {cid: values for cid, values in DEV_SCORES.items() if cid != "mnli:19:window"}
    with pytest.raises(ValueError, match="incomplete"):
        select_winners(configs, DEV_TARGETS, scores)


def test_evaluate_test_missing_legacy() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = {cid: values for cid, values in TEST_SCORES.items() if cid != "mnli:19:window"}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H1"] is None
    assert outcome.reasons["H1"] == "missing_window"


def test_evaluate_test_missing_window() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = {cid: values for cid, values in TEST_SCORES.items() if cid != "gte:8:window"}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H2"] is None
    assert outcome.reasons["H2"] == "missing_window"
    assert outcome.contrasts["H3"] is None
    assert outcome.reasons["H3"] == "missing_window"


def test_evaluate_test_missing_prefix() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = {cid: values for cid, values in TEST_SCORES.items() if cid != "gte:8:prefix"}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H1"] == pytest.approx(-2.0, abs=1e-10)
    assert outcome.contrasts["H3"] is None
    assert outcome.reasons["H3"] == "missing_prefix"


def test_evaluate_test_no_legacy_winner() -> None:
    modern = parse_config("gte:8:full")
    outcome = evaluate_test(TEST_TARGETS, TEST_SCORES, modern, None, delta=0.02)
    assert outcome.contrasts["H1"] is None
    assert outcome.reasons["H1"] == "no_legacy_winner"
    assert outcome.r_legacy is None


def test_evaluate_test_modern_missing() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = {cid: values for cid, values in TEST_SCORES.items() if cid != "gte:8:full"}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.reasons["H1"] == "missing_full"
    assert outcome.reasons["H2"] == "missing_full"
    assert outcome.undefined == "missing_full"


def test_evaluate_test_constant_legacy() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = dict(TEST_SCORES)
    scores["mnli:19:window"] = {"d1": 0.4, "d2": 0.4, "e1": 0.4}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H1"] is None
    assert outcome.reasons["H1"] == "constant_window"


def test_evaluate_test_constant_window() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = dict(TEST_SCORES)
    scores["gte:8:window"] = {"d1": 0.4, "d2": 0.4, "e1": 0.4}
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H2"] is None
    assert outcome.reasons["H2"] == "constant_window"
    assert outcome.contrasts["H3"] is None
    assert outcome.reasons["H3"] == "constant_window"
    assert outcome.undefined == "constant_window"


def test_evaluate_test_incomplete_side_column() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = dict(TEST_SCORES)
    scores["gte:8:window"] = {"d2": 0.5, "e1": 0.6}  # нет d1
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H2"] is None
    assert outcome.reasons["H2"] == "constant_window"


def test_evaluate_test_constant_modern_h2_reason() -> None:
    modern = parse_config("gte:8:full")
    legacy = parse_config("mnli:19:window")
    scores = dict(TEST_SCORES)
    scores["gte:8:full"] = {"d1": 0.4, "d2": 0.4, "e1": 0.4}  # константа → r None
    scores["gte:8:window"] = {"d1": 0.4, "d2": 0.4, "e1": 0.4}  # константа
    outcome = evaluate_test(TEST_TARGETS, scores, modern, legacy, delta=0.02)
    assert outcome.contrasts["H2"] is None
    assert outcome.reasons["H2"] == "constant_full"


# -- веха 3: выбор с кратностями, фиксированные слои -------------------------


def test_select_winners_rows_matches_mapping() -> None:
    from itersum.evaluation.h10.selection import select_winners_rows

    rows = [
        (item, DEV_TARGETS[item], {cid: DEV_SCORES[cid][item] for cid in DEV_SCORES})
        for item in ("a1", "a2", "b1")
    ]
    via_rows = select_winners_rows([parse_config(m) for m in FIXTURE_MODELS], rows)
    via_map = select_winners(
        [parse_config(m) for m in FIXTURE_MODELS], DEV_TARGETS, DEV_SCORES
    )
    assert via_rows.modern == via_map.modern
    assert via_rows.legacy == via_map.legacy
    assert via_rows.r == via_map.r


def test_select_winners_rows_weights_by_multiplicity() -> None:
    from itersum.evaluation.h10.selection import select_winners_rows

    configs = [parse_config("gte:8:full")]
    g1 = [
        ("a1", 0.0, {"gte:8:full": 0.0}),
        ("a2", 1.0, {"gte:8:full": 1.0}),
    ]
    g2 = [("b1", 1.0, {"gte:8:full": 0.0})]
    assert select_winners_rows(configs, [*g1, *g2]).r["gte:8:full"] == pytest.approx(0.5)
    # Кратность g1 меняет взвешенную корреляцию: 2/3, а не 0.5.
    weighted = select_winners_rows(configs, [*g1, *g1, *g2]).r["gte:8:full"]
    assert weighted == pytest.approx(2.0 / 3.0)


def test_select_winners_rows_no_eligible() -> None:
    from itersum.evaluation.h10.selection import select_winners_rows

    rows = [("a1", 1.0, {"gte:8:full": 0.5})]
    with pytest.raises(NoEligibleChoiceError):
        select_winners_rows([parse_config("gte:8:full")], rows)


def test_fixed_layer_correlations() -> None:
    from itersum.evaluation.h10.selection import fixed_layer_correlations

    result = select_winners(
        [parse_config(model) for model in FIXTURE_MODELS], DEV_TARGETS, DEV_SCORES
    )
    fixed = fixed_layer_correlations(result)
    assert set(fixed) == {"mbert:9:window", "mnli:19:window"}
    assert fixed["mnli:19:window"] == pytest.approx(0.6546536707079771, abs=1e-10)
    assert fixed["mbert:9:window"] is None


def test_tie_rule_higher_latency_never_wins() -> None:
    """Ничья по r: латентность решает ДО пиковой памяти (D5b.2).

    Кандидат с большей латентностью, но меньшей памятью обязан проиграть
    (различает ``!=`` и ``<`` в сравнении латентностей _prefer).
    """
    configs = [parse_config("gte:1:full"), parse_config("gte:2:full")]
    scores = {"gte:1:full": DEV_SCORES["gte:8:full"], "gte:2:full": DEV_SCORES["gte:8:full"]}
    costs = {
        "gte:1:full": CostInfo(p95_latency_ms=10.0, peak_bytes=1000),
        "gte:2:full": CostInfo(p95_latency_ms=20.0, peak_bytes=10),
    }
    result = select_winners(configs, DEV_TARGETS, scores, costs)
    assert result.modern is not None and result.modern.layer == 1
