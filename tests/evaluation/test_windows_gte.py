"""H9-D2 windowed matching tests: parameterized GTE windows over a generic
encoder — 512/513 and 8192/8193 boundaries with special tokens on either side,
asymmetric pairs, empty sides, batch padding, tail retention, single-pass
fitting sides, blockwise-vs-dense equivalence (H9-D4 TDD list)."""

from __future__ import annotations

from typing import Any

import pytest
from tests.evaluation.test_gte import make_encoder

from itersum.evaluation.windows import _greedy_f1, windowed_gte_match
from itersum.exceptions import InvalidConfigError


def dice(candidate: str, reference: str) -> float:
    """Expected F1 for one-hot embeddings: DICE 2·inter/(n+m) (CLS/SEP carry
    weight 0 in the aggregation, so only content tokens count)."""
    cand_words = set(candidate.split())
    ref_words = set(reference.split())
    inter = len(cand_words & ref_words)
    n, m = len(cand_words), len(ref_words)
    if n == 0 or m == 0:
        return 0.0
    p = inter / n
    r = inter / m
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def candidate_text(count: int) -> str:
    return " ".join(f"c{i}" for i in range(1, count + 1))


def reference_text(count: int) -> str:
    return " ".join(f"c{i}" for i in range(1, count + 1))


def match(candidate: str, reference: str, encoder: Any, limit: int) -> tuple[float, float, float]:
    return windowed_gte_match(candidate, reference, encoder, limit=limit)


# -- boundaries: 512 and 8192 limits, specials on either side --------------


def test_limit_512_fits_510_content_tokens() -> None:
    """510 content + 2 specials = 512 → single chunk, no overlap logic."""
    encoder = make_encoder()
    candidate = candidate_text(510)
    reference = "c1"
    p, r, f1 = match(candidate, reference, encoder, limit=512)
    assert (p, r) == pytest.approx((1 / 510, 1.0))
    assert f1 == pytest.approx(dice(candidate, reference))
    assert encoder.model.forward_calls == 2  # one batch call per side


def test_limit_512_513_with_specials_splits_candidate() -> None:
    """511 content + 2 specials = 513 > 512 → candidate splits into
    [0,510)+[460,511); the tail token must participate (H9-D4: 512/513)."""
    encoder = make_encoder()
    candidate = candidate_text(511)
    reference = "c511"
    p, r, f1 = match(candidate, reference, encoder, limit=512)
    assert f1 == pytest.approx(2 / (511 + 1))
    assert encoder.model.forward_calls == 2  # candidate chunks + reference, per side


def test_limit_512_513_with_specials_on_reference_side() -> None:
    encoder = make_encoder()
    candidate = "c1"
    reference = candidate_text(511)
    p, r, f1 = match(candidate, reference, encoder, limit=512)
    assert p == 1.0
    assert r == pytest.approx(1 / 511)


def test_limit_8192_fits_8190_content_tokens() -> None:
    """8190 content + 2 specials = 8192 → both sides fit; one pass each."""
    encoder = make_encoder()
    candidate = candidate_text(8190)
    reference = "c1"
    _, _, f1 = match(candidate, reference, encoder, limit=8192)
    assert f1 == pytest.approx(2 / (8190 + 1))
    assert encoder.model.forward_calls == 2


def test_limit_8192_8193_with_specials_splits_and_keeps_tail() -> None:
    """8191 content + 2 specials = 8193 > 8192 → two chunks; the very last
    token lives in the tail chunk and must match (H9-D4: 8192/8193)."""
    encoder = make_encoder()
    candidate = candidate_text(8191)
    reference = "c8191"
    _, _, f1 = match(candidate, reference, encoder, limit=8192)
    assert f1 == pytest.approx(2 / (8191 + 1))
    assert encoder.model.forward_calls == 2  # two chunks of one side = one call


def test_asymmetric_pair_fitting_side_is_single_pass() -> None:
    """One side overflows while the other fits: the fitting side must be
    encoded in one pass (H9-D2), the overflowing one windowed."""
    encoder = make_encoder()
    candidate = candidate_text(8191)  # overflows limit 8192
    reference = reference_text(20)  # fits
    _, _, f1 = match(candidate, reference, encoder, limit=8192)
    assert f1 == pytest.approx(dice(candidate, reference))
    assert encoder.model.forward_calls == 2  # 2 candidate chunks (one call) + 1 reference


def test_windowed_match_hand_calculated_1200() -> None:
    """Same hand-checkable construction as E3-D5 example 4, through the
    generic path with a non-default limit (2 000)."""
    encoder = make_encoder()
    candidate = candidate_text(1200)
    reference = " ".join(
        [f"c{i}" for i in list(range(1, 21)) + list(range(461, 471)) + list(range(921, 931))]
    )
    _, _, f1 = match(candidate, reference, encoder, limit=2000)
    assert f1 == pytest.approx(dice(candidate, reference))


# -- degenerate and guard cases --------------------------------------------


def test_empty_side_scores_zero_without_calls() -> None:
    encoder = make_encoder()
    assert match("", "x", encoder, limit=512) == (0.0, 0.0, 0.0)
    assert match("x", "", encoder, limit=512) == (0.0, 0.0, 0.0)
    assert encoder.model.forward_calls == 0


def test_whitespace_only_scores_zero() -> None:
    encoder = make_encoder()
    assert match("   ", "x", encoder, limit=512) == (0.0, 0.0, 0.0)


def test_limit_too_small_for_specials_raises() -> None:
    encoder = make_encoder()
    with pytest.raises(InvalidConfigError, match="limit"):
        match("a", "b", encoder, limit=1)  # 1 < 2 specials


def test_nonpositive_limit_raises() -> None:
    encoder = make_encoder()
    with pytest.raises(InvalidConfigError, match="limit"):
        match("a", "b", encoder, limit=0)


# -- multi-layer sweep (H9-D3): one pass, same scores per layer ---------------


def test_match_layers_consistent_with_single_layer() -> None:
    from itersum.evaluation.windows import GTE_NUM_LAYERS, windowed_gte_match_layers

    encoder = make_encoder()
    candidate = candidate_text(511)
    reference = "c1 c2 c3"
    layered = windowed_gte_match_layers(
        candidate, reference, encoder, limit=512
    )
    assert set(layered) == set(range(GTE_NUM_LAYERS + 1))
    # один проход модели на сторону, а не 13×2
    assert encoder.model.forward_calls == 2
    single = windowed_gte_match(candidate, reference, encoder, limit=512)
    for p, r, f1 in layered.values():
        # one-hot энкодер: косинусы не зависят от скаляра слоя → F1 совпадает
        assert (p, r, f1) == pytest.approx(single, abs=1e-6)


def test_match_layers_empty_side_zero_for_all() -> None:
    from itersum.evaluation.windows import windowed_gte_match_layers

    encoder = make_encoder()
    result = windowed_gte_match_layers("", "x", encoder, limit=512)
    assert all(value == (0.0, 0.0, 0.0) for value in result.values())
    assert encoder.model.forward_calls == 0


def test_match_layers_limit_validation() -> None:
    from itersum.evaluation.windows import windowed_gte_match_layers

    encoder = make_encoder()
    with pytest.raises(InvalidConfigError, match="limit"):
        windowed_gte_match_layers("a", "b", encoder, limit=1)


# -- idf weighting (H9-D6): веса токенов в матчинге ---------------------------


def test_idf_weighting_changes_f1() -> None:
    """Редкий токен с высоким idf сильнее влияет на F1, чем частый."""
    encoder = make_encoder()
    # idf: токен c2 (id 4) редкий (вес 10), остальные — вес 1
    idf = {3: 1.0, 4: 10.0, 5: 1.0}
    candidate = "c1 c2"
    reference = "c2 c3"
    # uniform: P = (1+1)/2 = 1, R = (1+1)/2 = 1 → F1 = 1? нет:
    # candidate {c1,c2} vs reference {c2,c3}: совпадение только c2.
    uniform = windowed_gte_match(candidate, reference, encoder, limit=512)
    weighted = windowed_gte_match(candidate, reference, encoder, limit=512, idf=idf)
    # c2 редкий: несовпадение c1/c3 наказывается меньше → F1 меняется
    assert weighted != pytest.approx(uniform)
    # точный расчёт: P = (w(c2)*1 + w(c1)*0)/(w(c2)+w(c1)) = 10/11;
    # R = (w(c2)*1 + w(c3)*0)/(w(c2)+w(c3)) = 10/11 → F1 = 10/11
    assert weighted[2] == pytest.approx(10 / 11)


def test_idf_special_tokens_zero_weight() -> None:
    """CLS/SEP остаются с нулевым весом при любом idf (правила E3)."""
    encoder = make_encoder()
    idf = {3: 7.0, 4: 7.0}
    candidate = "c1"
    reference = "c1"
    _, _, f1 = windowed_gte_match(candidate, reference, encoder, limit=512, idf=idf)
    assert f1 == pytest.approx(1.0)


def test_idf_unknown_token_uses_smoothing() -> None:
    """Токен без записи в таблице получает вес сглаживания (по умолчанию 1)."""
    encoder = make_encoder()
    idf = {4: 100.0}  # только c2
    candidate = "c1 c2"
    reference = "c2"
    # веса: c1 → smoothing 1, c2 → 100. P = (100*1 + 1*0)/101 = 100/101,
    # R = (100*1)/100 = 1.0
    p, r, _ = windowed_gte_match(candidate, reference, encoder, limit=512, idf=idf)
    assert p == pytest.approx(100 / 101)
    assert r == pytest.approx(1.0)


def test_idf_consistent_single_and_multi_layer() -> None:
    from itersum.evaluation.windows import windowed_gte_match_layers

    encoder = make_encoder()
    idf = {3: 2.0, 4: 5.0, 5: 1.0, 6: 1.0}
    candidate = "c1 c2 c3"
    reference = "c2 c3 c4"
    layered = windowed_gte_match_layers(candidate, reference, encoder, limit=512, idf=idf)
    single = windowed_gte_match(candidate, reference, encoder, limit=512, idf=idf)
    assert layered[12] == pytest.approx(single, abs=1e-6)


# -- blockwise maxima against the dense reference ---------------------------


def test_blockwise_maxima_equal_dense() -> None:
    import torch

    torch.manual_seed(0)
    for n, m, block in [(13, 17, 4), (7, 7, 3), (16, 2, 2), (3, 33, 5)]:
        candidate_rows = torch.randn(n, 8)
        reference_rows = torch.randn(m, 8)
        candidate_weights = [1.0] * n
        reference_weights = [1.0] * m
        dense = _greedy_f1(candidate_rows, reference_rows, candidate_weights, reference_weights)
        blocked = _greedy_f1(
            candidate_rows,
            reference_rows,
            candidate_weights,
            reference_weights,
            block_rows=block,
        )
        assert blocked == pytest.approx(dense, abs=1e-6), (n, m, block)


def test_blockwise_hand_checkable() -> None:
    import torch

    # two identical rows on the candidate side, one identical row on the
    # reference side: P = R = F1 = 1 regardless of blocking.
    rows = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    for block in (1, 2, 3, 8):
        p, r, f1 = _greedy_f1(rows[:2], rows[:1], [1.0] * 2, [1.0], block_rows=block)
        assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_blockwise_global_maxima_not_local() -> None:
    import torch

    # The candidate's best match sits far away in the reference list: a naive
    # windowed implementation that only pairs same-index windows would miss it.
    # Blockwise maxima must be global over the full other side.
    candidate = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    reference = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    p, r, f1 = _greedy_f1(candidate, reference, [1.0, 1.0], [1.0, 1.0, 1.0], block_rows=1)
    assert p == 1.0
    assert r == pytest.approx(1.0)


# -- per-position assembly: every token exactly once (tail retention) -------


def test_every_content_position_contributes_exactly_once() -> None:
    """For 8 191 content tokens with limit 8 192 every position 1..8191 must
    match its own token: F1 against the full copy is 1 only if the assembly
    contains each row exactly once and nothing is lost (I3-style coverage)."""
    encoder = make_encoder()
    text = candidate_text(8191)
    _, _, f1 = match(text, text, encoder, limit=8192)
    assert f1 == pytest.approx(1.0)


def test_identical_nonempty_f1_is_one() -> None:
    encoder = make_encoder()
    _, _, f1 = match("alpha beta gamma", "alpha beta gamma", encoder, limit=512)
    assert f1 == pytest.approx(1.0)


# -- model-marked: real GTE weights ----------------------------------------


@pytest.mark.model
def test_gte_short_pair_agrees_with_direct_hidden_state_scoring() -> None:
    """Independence gate (H9-D4): windowed path with one chunk per side must
    reproduce a direct FP32 hidden-state cosine F1 within 1e-4."""
    import torch

    from itersum.evaluation.gte import load_gte_encoder

    encoder = load_gte_encoder(layer=12)
    candidate = "The committee reviewed the proposal and approved the budget."
    reference = "The panel examined the plan and endorsed the funding."

    ids = encoder.tokenizer(candidate, add_special_tokens=True, return_tensors="pt")
    ref_ids = encoder.tokenizer(reference, add_special_tokens=True, return_tensors="pt")
    device = encoder.device
    ids = {key: value.to(device) for key, value in ids.items()}
    ref_ids = {key: value.to(device) for key, value in ref_ids.items()}
    with torch.inference_mode():
        cand_out = encoder.model(**ids, output_hidden_states=True)
        ref_out = encoder.model(**ref_ids, output_hidden_states=True)
    cand_vecs = cand_out.hidden_states[12][0, 1:-1].float()
    ref_vecs = ref_out.hidden_states[12][0, 1:-1].float()
    cand_norm = torch.nn.functional.normalize(cand_vecs, dim=-1)
    ref_norm = torch.nn.functional.normalize(ref_vecs, dim=-1)
    sim = cand_norm @ ref_norm.transpose(0, 1)
    p = float(sim.max(dim=1).values.mean())
    r = float(sim.max(dim=0).values.mean())
    direct = 2 * p * r / (p + r)

    ours_p, ours_r, ours_f1 = windowed_gte_match(candidate, reference, encoder, limit=8192)
    assert ours_f1 == pytest.approx(direct, abs=1e-4)
    assert ours_p == pytest.approx(p, abs=1e-4)
    assert ours_r == pytest.approx(r, abs=1e-4)


@pytest.mark.model
def test_gte_identical_text_f1_near_one() -> None:
    from itersum.evaluation.gte import load_gte_encoder

    encoder = load_gte_encoder(layer=12)
    text = "Раз, два, три, четыре, пять — вышел зайчик погулять."
    _, _, f1 = windowed_gte_match(text, text, encoder, limit=8192)
    assert f1 == pytest.approx(1.0, abs=1e-4)


@pytest.mark.model
def test_gte_no_truncation_over_limit() -> None:
    """A side above the 8 192 limit must be handled by explicit windows, not
    by silently truncating the input (H9-D2). 8 200 words are way over 8 192
    GTE tokens, so the windowed path must assemble every token."""
    from itersum.evaluation.gte import load_gte_encoder

    encoder = load_gte_encoder(layer=12)
    # 8 200 distinct words tokenize to ≥ 8 200 tokens → over the limit.
    text = " ".join(f"слово{i}" for i in range(8200))
    _, _, f1 = windowed_gte_match(text, text, encoder, limit=8192)
    assert f1 == pytest.approx(1.0, abs=1e-4)
