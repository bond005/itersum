"""H10-D5a веха 3: планировщики full/window/prefix и жадный F1 на NumPy.

Офлайн-тесты без torch/transformers: планы промежутков и провенанс на числах,
сборка чанков на фейковом токенизаторе, жадный матчинг на детерминированных
векторах фейкового адаптера. Границы 510/511/512/513 и 8190/8191 повторяют
приёмку D5a; согласие с torch-эталоном windows.py проверяют модельные тесты.
"""

from __future__ import annotations

import numpy as np
import pytest

from itersum.evaluation.h10.matching import (
    CONTENT_BUDGET,
    EmptySideError,
    SideOverflowError,
    greedy_f1,
    match_pair,
    spans_for,
    window_budget,
)
from itersum.evaluation.windows import chunk_spans, dedup_provenance, side_plan


class FakeTokenizer:
    """Токенизатор: CLS=101, SEP=102, build_inputs_with_special_tokens."""

    def build_inputs_with_special_tokens(self, ids):
        return [101, *list(ids), 102]


class FakeAdapter:
    """Детерминированный энкодер: вектор токена зависит только от его ID."""

    def __init__(self, seed: int = 7, max_length: int = 8192, specials: int = 2):
        self._rng = np.random.default_rng(seed)
        self._vectors: dict[int, np.ndarray] = {}
        self.max_length = max_length
        self._specials = specials
        self.tokenizer = FakeTokenizer()

    def tokenize(self, text: str) -> list[int]:
        return [int(part) for part in text.split()] if text.strip() else []

    @property
    def special_token_count(self) -> int:
        return self._specials

    def hidden_states(self, chunk_ids) -> np.ndarray:
        width = max(len(row) for row in chunk_ids)
        rows = [self._row(token_id) for row in chunk_ids for token_id in row]
        batch = np.zeros((len(chunk_ids), width, 4), dtype=np.float32)
        offset = 0
        for index, row in enumerate(chunk_ids):
            for column, vector in enumerate(rows[offset : offset + len(row)]):
                batch[index, column] = vector
            offset += len(row)
        return batch

    def _row(self, token_id: int) -> np.ndarray:
        if token_id not in self._vectors:
            self._vectors[token_id] = self._rng.normal(size=4).astype(np.float32)
        return self._vectors[token_id]


@pytest.fixture
def adapter() -> FakeAdapter:
    return FakeAdapter()


def ids(text: str) -> list[int]:
    return [int(part) for part in text.split()]


class TestWindowBudget:
    def test_standard(self):
        assert window_budget(2) == CONTENT_BUDGET == 510

    def test_recomputed_for_other_special_counts(self):
        assert window_budget(4) == 508

    def test_no_specials(self):
        assert window_budget(0) == 512

    def test_too_many_specials(self):
        with pytest.raises(ValueError):
            window_budget(512)


class TestSpans:
    def test_window_510_single(self):
        assert spans_for(510, "window", limit=512, specials=2) == [(0, 510)]

    def test_window_511_two(self):
        assert spans_for(511, "window", limit=512, specials=2) == [(0, 510), (460, 511)]

    def test_window_512(self):
        assert spans_for(512, "window", limit=512, specials=2) == [(0, 510), (460, 512)]

    def test_window_513(self):
        assert spans_for(513, "window", limit=512, specials=2) == [(0, 510), (460, 513)]

    def test_window_empty(self):
        assert spans_for(0, "window", limit=512, specials=2) == []

    def test_prefix_truncates(self):
        assert spans_for(5, "prefix", limit=512, specials=2) == [(0, 5)]
        assert spans_for(510, "prefix", limit=512, specials=2) == [(0, 510)]
        assert spans_for(600, "prefix", limit=512, specials=2) == [(0, 510)]

    def test_prefix_empty(self):
        assert spans_for(0, "prefix", limit=512, specials=2) == []

    def test_full_fits_at_limit(self):
        assert spans_for(8190, "full", limit=8192, specials=2) == [(0, 8190)]
        assert spans_for(510, "full", limit=512, specials=2) == [(0, 510)]

    def test_full_overflow_one_over(self):
        with pytest.raises(SideOverflowError):
            spans_for(8191, "full", limit=8192, specials=2)
        with pytest.raises(SideOverflowError):
            spans_for(511, "full", limit=512, specials=2)

    def test_full_empty(self):
        assert spans_for(0, "full", limit=512, specials=2) == []

    def test_unknown_mode(self):
        with pytest.raises(ValueError):
            spans_for(3, "bogus", limit=512, specials=2)


class TestProvenance:
    def test_centrality_and_earlier_tie(self):
        assert dedup_provenance(6, [(0, 4), (2, 6)]) == [0, 0, 0, 0, 1, 1]

    def test_each_position_once_511(self):
        spans = spans_for(511, "window", limit=512, specials=2)
        provenance = dedup_provenance(511, spans)
        assert len(provenance) == 511
        assert sorted(set(provenance)) == [0, 1]

    def test_each_position_once_513(self):
        spans = spans_for(513, "window", limit=512, specials=2)
        provenance = dedup_provenance(513, spans)
        assert len(provenance) == 513
        assert sorted(set(provenance)) == [0, 1]

    def test_chunk_spans_empty(self):
        assert chunk_spans(0, 510, 460) == []


class TestSidePlan:
    def test_single_chunk_matches_encode(self):
        content = [1, 2, 3]
        chunks, plan = side_plan(content, [(0, 3)], [0, 0, 0], FakeTokenizer())
        assert chunks == [[101, 1, 2, 3, 102]]
        assert plan == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]

    def test_window_511_plan_covers_cls_content_sep(self):
        content = list(range(511))
        spans = spans_for(511, "window", limit=512, specials=2)
        provenance = dedup_provenance(511, spans)
        chunks, plan = side_plan(content, spans, provenance, FakeTokenizer())
        assert len(plan) == 513  # CLS + 511 + SEP
        assert plan[0] == (0, 0)
        assert plan[-1] == (1, len(chunks[1]) - 1)
        # Каждая содержательная позиция представлена ровно один раз.
        rows = [chunks[chunk_index][row] for chunk_index, row in plan[1:-1]]
        assert rows == content


class TestGreedy:
    def test_identical_rows_give_one(self):
        rows = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        p, r, f1 = greedy_f1(rows, rows, [1.0, 1.0], [1.0, 1.0])
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)
        assert f1 == pytest.approx(1.0)

    def test_reversal_swaps_p_and_r(self):
        candidate = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        reference = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        p, r, f1 = greedy_f1(candidate, reference, [1.0, 1.0], [1.0, 1.0])
        r_, p_, f1_ = greedy_f1(reference, candidate, [1.0, 1.0], [1.0, 1.0])
        assert f1 == pytest.approx(f1_)
        assert p == pytest.approx(p_)
        assert r == pytest.approx(r_)

    def test_framing_rows_zero_weight(self):
        # Обрамление ортогонально содержанию: оно остаётся целью матчинга
        # (может поглощать максимумы), но не входит в агрегацию (D5a).
        candidate = np.array(
            [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        reference = np.array(
            [[0, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.float32
        )
        weights = [0.0, 1.0, 1.0, 0.0]
        got = greedy_f1(candidate, reference, weights, weights)
        core = greedy_f1(candidate[1:3], reference[1:3], [1.0, 1.0], [1.0, 1.0])
        assert got == pytest.approx(core)

    def test_framing_rows_absorb_matches_without_aggregating(self):
        # Обрамление может стать целью матчинга содержательного токена
        # (изменяя P/R), но само в агрегацию не входит (вес 0).
        candidate = np.array([[9.0, 9.0], [0.0, 1.0]], dtype=np.float32)
        reference = np.array([[9.0, 9.0], [1.0, 0.0]], dtype=np.float32)
        p, r, f1 = greedy_f1(candidate, reference, [0.0, 1.0], [0.0, 1.0])
        # Содержательный [0,1] совпадает с обрамлением эталона [9,9] (cos ≈ 0.707);
        # обрамление кандидата, в свою очередь, поглощает матч содержания эталона.
        assert p == pytest.approx(2.0**-0.5)
        assert r == pytest.approx(2.0**-0.5)
        assert f1 == pytest.approx(2.0**-0.5)

    def test_blocked_equals_dense(self):
        rng = np.random.default_rng(42)
        candidate = rng.normal(size=(13, 8)).astype(np.float32)
        reference = rng.normal(size=(17, 8)).astype(np.float32)
        dense = greedy_f1(candidate, reference, [1.0] * 13, [1.0] * 17, block_rows=None)
        for block in (1, 2, 3, 8):
            blocked = greedy_f1(
                candidate, reference, [1.0] * 13, [1.0] * 17, block_rows=block
            )
            assert blocked == pytest.approx(dense, abs=1e-6)

    def test_zero_weights_rejected(self):
        rows = np.array([[1.0, 0.0]], dtype=np.float32)
        with pytest.raises(ValueError):
            greedy_f1(rows, rows, [0.0], [0.0])

    def test_nonfinite_propagates_for_flagging(self):
        candidate = np.array([[np.nan, 0.0]], dtype=np.float32)
        reference = np.array([[1.0, 0.0]], dtype=np.float32)
        p, r, f1 = greedy_f1(candidate, reference, [1.0], [1.0])
        assert not np.isfinite(f1)


class TestMatchPair:
    def test_identical_texts(self, adapter):
        p, r, f1 = match_pair("1 2 3", "1 2 3", adapter, "window")
        assert (p, r, f1) == pytest.approx((1.0, 1.0, 1.0))

    def test_empty_sides_rejected(self, adapter):
        with pytest.raises(EmptySideError):
            match_pair("", "1 2", adapter, "window")
        with pytest.raises(EmptySideError):
            match_pair("1 2", " ", adapter, "window")

    def test_full_overflow(self):
        adapter = FakeAdapter(max_length=512)
        overflowing = " ".join(str(i) for i in range(511))
        with pytest.raises(SideOverflowError):
            match_pair(overflowing, "1 2", adapter, "full")
        fitting = " ".join(str(i) for i in range(510))
        p, r, f1 = match_pair(fitting, "1 2", adapter, "full")
        assert np.isfinite(f1)

    def test_prefix_ties_for_shared_prefix(self, adapter):
        # Длинные стороны с общим началом из 520 токенов: prefix обрезает до
        # 510 — полное совпадение (F1 = 1), а window/full видят разницу концовок.
        shared = " ".join(str(i) for i in range(520))
        reference_a = shared + " 900"
        reference_b = shared + " 901"
        prefix_a = match_pair(shared, reference_a, adapter, "prefix")
        prefix_b = match_pair(shared, reference_b, adapter, "prefix")
        assert prefix_a[2] == pytest.approx(1.0)
        assert prefix_b[2] == pytest.approx(1.0)
        window_a = match_pair(shared, reference_a, adapter, "window")
        window_b = match_pair(shared, reference_b, adapter, "window")
        assert window_a[2] != pytest.approx(window_b[2])
        full_a = match_pair(shared, reference_a, adapter, "full")
        full_b = match_pair(shared, reference_b, adapter, "full")
        assert full_a[2] != pytest.approx(full_b[2])

    def test_short_side_window_equals_prefix(self, adapter):
        window = match_pair("1 2 3 4", "1 2 5 6", adapter, "window")
        prefix = match_pair("1 2 3 4", "1 2 5 6", adapter, "prefix")
        assert window == pytest.approx(prefix)

    def test_reversal_swaps_p_r(self, adapter):
        p, r, f1 = match_pair("1 2 3", "1 2 4", adapter, "window")
        r_, p_, f1_ = match_pair("1 2 4", "1 2 3", adapter, "window")
        assert f1 == pytest.approx(f1_)
        assert p == pytest.approx(p_)
        assert r == pytest.approx(r_)

    def test_unknown_mode(self, adapter):
        with pytest.raises(ValueError):
            match_pair("1 2", "1 2", adapter, "bogus")
