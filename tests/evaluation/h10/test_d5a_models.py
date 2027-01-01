"""H10-D5a веха 3: модельные тесты на настоящих весах (метка ``model``).

Запуск локально на GPU с ``HF_HUB_OFFLINE=1`` (офлайн-кэш HF, без сети);
в основную сюиту не входит. Проверяются: загрузка шести закреплённых
ревизий D5a, specials == 2 у всех токенизаторов, границы 510/511/512/513 и
8190/8191 вместе с обрамлением, асимметричное переполнение, повторяющиеся
токены перекрытия, F1 ≈ 1 для одинаковых текстов, перестановка P/R,
плотный ≡ блочный, согласие NumPy-реализации h10 с torch-эталоном
windows.py (фикс-слои H9) в пределах 1e−4, согласие коротких сторон между
full/window/prefix и ничья префикса при различающихся концовках.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

pytestmark = [pytest.mark.model, pytest.mark.timeout(900)]

from itersum.evaluation.h10.encoders import EncoderHandle, load_handle  # noqa: E402
from itersum.evaluation.h10.matching import (  # noqa: E402
    SideOverflowError,
    match_pair,
    plan_side,
    spans_for,
)

# Фикс-слои H9 и применимые языки (таблица D5a).
FIXED = {
    "gte": (12, ("en", "ru")),
    "bge": (12, ("en", "ru")),
    "mbert": (9, ("en", "ru")),
    "xlmr": (6, ("en", "ru")),
    "mnli": (19, ("en",)),
    "rosberta": (20, ("ru",)),
}

EN_SHORT_REFERENCE = (
    "The quick brown fox jumps over the lazy dog. "
    "Generative models compress long documents into short answers. "
)
EN_SHORT_CANDIDATE = (
    "A quick brown fox leaps over a lazy dog. "
    "Language models summarize long texts briefly. "
)
RU_SHORT_REFERENCE = (
    "Быстрая бурая лиса прыгает через ленивую собаку. "
    "Генеративные модели сжимают длинные документы в короткие ответы. "
)
RU_SHORT_CANDIDATE = (
    "Шустрая рыжая лиса перепрыгивает ленивого пса. "
    "Языковые модели кратко пересказывают длинные тексты. "
)

SINGLE_TOKENS = ("word", "the", "cat", "dog", "дом", "лиса", "кот")


@pytest.fixture(scope="module")
def handles() -> Mapping[str, EncoderHandle]:
    device = "cuda"
    import torch

    if not torch.cuda.is_available():
        pytest.skip("model tests require a CUDA device")
    loaded: dict[str, EncoderHandle] = {}
    for key in FIXED:
        loaded[key] = load_handle(key, device=device)
    return loaded


def single_token(handle: EncoderHandle, prefer: str | None = None) -> str:
    candidates = [prefer, *SINGLE_TOKENS] if prefer is not None else list(SINGLE_TOKENS)
    for word in candidates:
        if word is not None and len(handle.tokenize(word)) == 1:
            return word
    raise AssertionError("no single-token word found")


def padded_text(handle: EncoderHandle, n: int, tail: str = "") -> str:
    """Текст ровно из ``n + len(tail)`` токенов (повтор одного слова + хвост)."""
    base = single_token(handle)
    text = " ".join([base] * n)
    if tail:
        text = f"{text} {tail}"
    ids = handle.tokenize(text)
    assert len(ids) == n + len(handle.tokenize(tail)) if tail else len(ids) == n
    return text


class TestLoading:
    def test_all_six_load_with_pinned_revisions(self, handles):
        from itersum.evaluation.h10.contracts import MODELS

        for key, handle in handles.items():
            spec = MODELS[key]
            assert handle.revision == spec.revision
            assert handle.max_length == spec.limit
            assert handle.layers == spec.layers
            assert handle.languages == spec.languages

    def test_all_six_tokenizers_have_two_specials(self, handles):
        for handle in handles.values():
            assert handle.special_token_count() == 2

    def test_tokenize_without_specials(self, handles):
        for handle in handles.values():
            ids = handle.tokenize("simple words")
            assert ids and all(isinstance(token, int) for token in ids)


class TestBoundaries:
    def test_window_spans_with_real_specials(self, handles):
        for handle in handles.values():
            specials = handle.special_token_count()
            assert specials == 2
            assert spans_for(510, "window", limit=512, specials=specials) == [(0, 510)]
            assert spans_for(511, "window", limit=512, specials=specials) == [
                (0, 510),
                (460, 511),
            ]
            assert spans_for(512, "window", limit=512, specials=specials) == [
                (0, 510),
                (460, 512),
            ]
            assert spans_for(513, "window", limit=512, specials=specials) == [
                (0, 510),
                (460, 513),
            ]

    @pytest.mark.parametrize("key", ["gte", "bge"])
    def test_full_boundary_8190_8191(self, handles, key):
        handle = handles[key]
        text_8190 = padded_text(handle, 8190)
        text_8191 = padded_text(handle, 8191)
        assert spans_for(8190, "full", limit=handle.max_length, specials=2) == [
            (0, 8190)
        ]
        with pytest.raises(SideOverflowError):
            spans_for(8191, "full", limit=handle.max_length, specials=2)
        # window/prefix на 8191 токенов переполнением не являются.
        assert len(spans_for(8191, "window", limit=512, specials=2)) > 1
        assert spans_for(8191, "prefix", limit=512, specials=2) == [(0, 510)]
        del text_8190, text_8191
    @pytest.mark.parametrize("key", ["mbert", "xlmr", "mnli", "rosberta"])
    def test_legacy_limit_512(self, handles, key):
        handle = handles[key]
        assert handle.max_length == 512
        with pytest.raises(SideOverflowError):
            spans_for(511, "full", limit=handle.max_length, specials=2)
        assert spans_for(510, "full", limit=handle.max_length, specials=2) == [(0, 510)]

    def test_asymmetric_overflow_gte(self, handles):
        handle = handles["gte"]
        encoder = handle.encoder(12)
        huge = padded_text(handle, 8191)
        with pytest.raises(SideOverflowError):
            match_pair(huge, "short reference", encoder, "full")
        with pytest.raises(SideOverflowError):
            match_pair("short candidate", huge, encoder, "full")

    def test_duplicate_overlap_tokens_each_position_once(self, handles):
        handle = handles["gte"]
        text = padded_text(handle, 600)
        _, _, plan = plan_side(handle.encoder(12), text, "window")
        assert len(plan) == 602  # CLS + 600 позиций + SEP, каждая ровно один раз
        p, r, f1 = match_pair(text, text, handle.encoder(12), "window")
        assert (p, r, f1) == pytest.approx((1.0, 1.0, 1.0), abs=1e-4)


class TestAgreement:
    @pytest.mark.parametrize("key", sorted(FIXED))
    def test_numpy_matches_torch_reference_on_long_pairs(self, handles, key):
        from itersum.evaluation.windows import windowed_gte_match

        layer, languages = FIXED[key]
        handle = handles[key]
        encoder = handle.encoder(layer)
        for language in languages:
            tail_a = (
                "one two three" if language == "en" else "один два три"
            )
            tail_b = (
                "four five six" if language == "en" else "четыре пять шесть"
            )
            reference = padded_text(handle, 560, tail=tail_a)
            candidate = padded_text(handle, 560, tail=tail_b)
            p_t, r_t, f_t = windowed_gte_match(candidate, reference, encoder, 512)
            p_n, r_n, f_n = match_pair(candidate, reference, encoder, "window")
            assert abs(p_t - p_n) <= 1e-4, (key, language, "p")
            assert abs(r_t - r_n) <= 1e-4, (key, language, "r")
            assert abs(f_t - f_n) <= 1e-4, (key, language, "f1")

    @pytest.mark.parametrize("key", sorted(FIXED))
    def test_numpy_matches_torch_reference_on_short_pairs(self, handles, key):
        from itersum.evaluation.windows import windowed_gte_match

        layer, languages = FIXED[key]
        handle = handles[key]
        encoder = handle.encoder(layer)
        for language in languages:
            reference = EN_SHORT_REFERENCE if language == "en" else RU_SHORT_REFERENCE
            candidate = EN_SHORT_CANDIDATE if language == "en" else RU_SHORT_CANDIDATE
            p_t, r_t, f_t = windowed_gte_match(candidate, reference, encoder, 512)
            p_n, r_n, f_n = match_pair(candidate, reference, encoder, "window")
            assert abs(p_t - p_n) <= 1e-4
            assert abs(r_t - r_n) <= 1e-4
            assert abs(f_t - f_n) <= 1e-4

    @pytest.mark.parametrize("key", ["gte", "bge"])
    def test_short_sides_agree_across_modes(self, handles, key):
        handle = handles[key]
        encoder = handle.encoder(12)
        reference = EN_SHORT_REFERENCE
        candidate = EN_SHORT_CANDIDATE
        window = match_pair(candidate, reference, encoder, "window")
        prefix = match_pair(candidate, reference, encoder, "prefix")
        full = match_pair(candidate, reference, encoder, "full")
        assert full == pytest.approx(window, abs=1e-4)
        assert prefix == pytest.approx(window, abs=1e-4)

    def test_dense_equals_blocked(self, handles):
        handle = handles["gte"]
        text_a = padded_text(handle, 560, tail="one two")
        text_b = padded_text(handle, 560, tail="three four")
        dense = match_pair(text_a, text_b, handle.encoder(12), "window")
        blocked = match_pair(text_a, text_b, handle.encoder(12), "window", block_rows=64)
        assert blocked == pytest.approx(dense, abs=1e-6)


class TestInvariants:
    @pytest.mark.parametrize("key", sorted(FIXED))
    def test_identical_texts_f1_one(self, handles, key):
        layer, languages = FIXED[key]
        handle = handles[key]
        text = padded_text(handle, 120)
        p, r, f1 = match_pair(text, text, handle.encoder(layer), "window")
        assert (p, r, f1) == pytest.approx((1.0, 1.0, 1.0), abs=1e-4)

    def test_reversal_swaps_p_and_r(self, handles):
        handle = handles["gte"]
        encoder = handle.encoder(12)
        p, r, f1 = match_pair(EN_SHORT_CANDIDATE, EN_SHORT_REFERENCE, encoder, "full")
        p2, r2, f2 = match_pair(EN_SHORT_REFERENCE, EN_SHORT_CANDIDATE, encoder, "full")
        # Перестановка сторон меняет P и R местами; F1 сохраняется.
        assert p == pytest.approx(r2, abs=1e-5)
        assert r == pytest.approx(p2, abs=1e-5)
        assert f1 == pytest.approx(f2, abs=1e-5)

    def test_prefix_ties_with_different_endings(self, handles):
        handle = handles["gte"]
        encoder = handle.encoder(12)
        shared = padded_text(handle, 520)
        reference_a = padded_text(handle, 520, tail="alpha beta")
        reference_b = padded_text(handle, 520, tail="gamma delta")
        prefix_a = match_pair(shared, reference_a, encoder, "prefix")
        prefix_b = match_pair(shared, reference_b, encoder, "prefix")
        assert prefix_a[2] == pytest.approx(1.0, abs=1e-4)
        assert prefix_b[2] == pytest.approx(1.0, abs=1e-4)
        window_a = match_pair(shared, reference_a, encoder, "window")
        window_b = match_pair(shared, reference_b, encoder, "window")
        assert abs(window_a[2] - window_b[2]) > 1e-4
        full_a = match_pair(shared, reference_a, encoder, "full")
        full_b = match_pair(shared, reference_b, encoder, "full")
        assert abs(full_a[2] - full_b[2]) > 1e-4

    def test_peak_bytes_measured_on_cuda(self, handles):
        handle = handles["gte"]
        encoder = handle.encoder(12)
        match_pair(EN_SHORT_CANDIDATE, EN_SHORT_REFERENCE, encoder, "window")
        assert isinstance(encoder.last_peak_bytes, int)
        assert encoder.last_peak_bytes >= 0
